"""Mini Hybrid CED / MLA + Sparse / SWA structural reference fixture (M2-04).

A 4-layer hybrid (2 encoder + 2 decoder) model exercising:

* low-rank KV compression (``wqkv_a``),
* absorbed query projection (``q_b``),
* a sparse indexer selecting top-k KV positions,
* MLA attention plus a sliding-window-attention (SWA) branch in the encoder,
* a cross-layer ``kv_share`` edge from the encoder MLA block to the decoder,
* a Sparse MoE block in the decoder,
* phase-gated ``layer_groups`` (encoder: prefill-only, decoder: prefill+decode).
"""

from __future__ import annotations

from roofsim.frontends.spec_builder import SpecGraphBuilder
from roofsim.ir.simgraph import LayerGroup, OpType, SimGraph, SimNode, TensorMeta

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False


GRAPH_ID = "mini_mla_sparse"
DEFAULT_CONFIG = {
    "vocab_size": 128,
    "hidden_size": 64,
    "n_encoder_layers": 2,
    "n_decoder_layers": 2,
    "n_heads": 4,
    "kv_rank": 32,
    "sparse_top_k": 4,
    "swa_window": 4,
    "intermediate_size": 128,
    "n_routed_experts": 4,
    "top_k": 2,
    "batch_size": 2,
    "seq_len": 8,
}


def _tensor(name: str, shape: list[int | str], dtype: str = "bf16") -> TensorMeta:
    return TensorMeta(name=name, shape=shape, dtype=dtype)


def build_simgraph() -> SimGraph:
    h = "H"
    rank = "RANK"

    graph = (
        SpecGraphBuilder(GRAPH_ID, model_name="Mini MLA+Sparse Hybrid")
        .add_layer_group(
            LayerGroup(
                group_id="encoder_layer",
                repeat=2,
                stage="encoder",
                display_name="Hybrid MLA/SWA Encoder Block",
                active_in_phases=["prefill"],
            )
        )
        .add_layer_group(
            LayerGroup(
                group_id="decoder_layer",
                repeat=2,
                stage="decoder",
                display_name="MLA + Sparse MoE Decoder Block",
                active_in_phases=["prefill", "decode"],
            )
        )
        .add_layer_group(
            LayerGroup(group_id="lm_head_group", repeat=1, stage="head",
                       display_name="LM Head")
        )
        .add_node(
            SimNode(
                node_id="embed",
                op_type=OpType.EMBEDDING,
                name="token_embedding",
                inputs=[_tensor("input_ids", ["M"], "int32")],
                weights=[_tensor("embed_weight", ["V", h])],
                outputs=[_tensor("hidden", ["M", h])],
            )
        )
        # ================= Encoder (prefill-only) =================
        .add_node(
            SimNode(
                node_id="enc_input_norm",
                op_type=OpType.NORM,
                layer_group_id="encoder_layer",
                name="rms_norm",
                inputs=[_tensor("hidden", ["M", h])],
                weights=[_tensor("norm_weight", [h])],
                outputs=[_tensor("enc_normed", ["M", h])],
                attributes={"norm_kind": "rmsnorm"},
            )
        )
        .add_node(
            SimNode(
                node_id="enc_wqkv_a",
                op_type=OpType.GEMM,
                layer_group_id="encoder_layer",
                name="low_rank_kv_down_proj",
                inputs=[_tensor("enc_normed", ["M", h])],
                weights=[_tensor("w_qkv_a", [h, rank], "fp8")],
                outputs=[_tensor("kv_compressed", ["M", rank])],
                compute_dtype="fp8",
                attributes={"low_rank_kv": True, "kv_rank": 512},
            )
        )
        .add_node(
            SimNode(
                node_id="enc_q_b",
                op_type=OpType.GEMM,
                layer_group_id="encoder_layer",
                name="absorbed_q_up_proj",
                inputs=[_tensor("kv_compressed", ["M", rank])],
                weights=[_tensor("q_b", [rank, h], "fp8")],
                outputs=[_tensor("q_absorbed", ["M", h])],
                compute_dtype="fp8",
                attributes={"absorbed_q": True},
            )
        )
        .add_node(
            SimNode(
                node_id="enc_sparse_indexer",
                op_type=OpType.SPARSE_INDEXER,
                layer_group_id="encoder_layer",
                name="sparse_topk_indexer",
                inputs=[
                    _tensor("q_absorbed", ["M", h]),
                    _tensor("kv_compressed", ["M", rank]),
                ],
                outputs=[_tensor("selected_indices", ["M", "TOP_K"], "int32")],
                attributes={"top_k": 2048, "indexer_kind": "mla_indexer"},
            )
        )
        .add_node(
            SimNode(
                node_id="enc_mla_attn",
                op_type=OpType.ATTENTION,
                layer_group_id="encoder_layer",
                name="mla_attention",
                inputs=[
                    _tensor("q_absorbed", ["M", h]),
                    _tensor("kv_compressed", ["M", rank]),
                    _tensor("shared_kv_cache", ["B", "S_ctx", "RANK + ROPE_DIM"]),
                    _tensor("selected_indices", ["M", "TOP_K"], "int32"),
                ],
                outputs=[_tensor("mla_out", ["M", h])],
                attributes={
                    "attention_kind": "mla",
                    "num_q_heads": 16,
                    "kv_lora_rank": 512,
                    "qk_rope_head_dim": 64,
                    "sparse": True,
                },
            )
        )
        .add_node(
            SimNode(
                node_id="enc_swa_attn",
                op_type=OpType.ATTENTION,
                layer_group_id="encoder_layer",
                name="sliding_window_attention",
                inputs=[_tensor("enc_normed", ["M", h])],
                outputs=[_tensor("swa_out", ["M", h])],
                attributes={
                    "attention_kind": "swa",
                    "window_size": 4096,
                    "num_q_heads": 16,
                },
            )
        )
        .add_node(
            SimNode(
                node_id="enc_attn_merge",
                op_type=OpType.ELEMENTWISE,
                layer_group_id="encoder_layer",
                name="hybrid_attn_merge",
                inputs=[_tensor("mla_out", ["M", h]), _tensor("swa_out", ["M", h])],
                outputs=[_tensor("enc_attn_out", ["M", h])],
                attributes={"elementwise_kind": "add"},
            )
        )
        .add_node(
            SimNode(
                node_id="enc_o_proj",
                op_type=OpType.GEMM,
                layer_group_id="encoder_layer",
                name="o_proj_gemm",
                inputs=[_tensor("enc_attn_out", ["M", h])],
                weights=[_tensor("w_o", [h, h], "fp8")],
                outputs=[_tensor("enc_attn_proj", ["M", h])],
                compute_dtype="fp8",
            )
        )
        .add_node(
            SimNode(
                node_id="enc_residual_1",
                op_type=OpType.ELEMENTWISE,
                layer_group_id="encoder_layer",
                name="residual_add",
                inputs=[
                    _tensor("hidden", ["M", h]),
                    _tensor("enc_attn_proj", ["M", h]),
                ],
                outputs=[_tensor("enc_hidden_1", ["M", h])],
                attributes={"elementwise_kind": "add"},
            )
        )
        .add_node(
            SimNode(
                node_id="enc_mlp_norm",
                op_type=OpType.NORM,
                layer_group_id="encoder_layer",
                name="rms_norm_mlp",
                inputs=[_tensor("enc_hidden_1", ["M", h])],
                weights=[_tensor("norm_weight", [h])],
                outputs=[_tensor("enc_normed_mlp", ["M", h])],
                attributes={"norm_kind": "rmsnorm"},
            )
        )
        .add_node(
            SimNode(
                node_id="enc_gate_up",
                op_type=OpType.GEMM,
                layer_group_id="encoder_layer",
                name="swiglu_gate_up",
                inputs=[_tensor("enc_normed_mlp", ["M", h])],
                weights=[_tensor("w_gate_up", [h, 2 * 5632], "fp8")],
                outputs=[_tensor("enc_gate_up", ["M", 2 * 5632])],
                compute_dtype="fp8",
            )
        )
        .add_node(
            SimNode(
                node_id="enc_silu",
                op_type=OpType.ACTIVATION,
                layer_group_id="encoder_layer",
                name="silu",
                inputs=[_tensor("enc_gate_up", ["M", 2 * 5632])],
                outputs=[_tensor("enc_act", ["M", 5632])],
                attributes={"activation_kind": "silu"},
            )
        )
        .add_node(
            SimNode(
                node_id="enc_down",
                op_type=OpType.GEMM,
                layer_group_id="encoder_layer",
                name="swiglu_down",
                inputs=[_tensor("enc_act", ["M", 5632])],
                weights=[_tensor("w_down", [5632, h], "fp8")],
                outputs=[_tensor("enc_mlp_out", ["M", h])],
                compute_dtype="fp8",
            )
        )
        .add_node(
            SimNode(
                node_id="enc_residual_2",
                op_type=OpType.ELEMENTWISE,
                layer_group_id="encoder_layer",
                name="residual_add_mlp",
                inputs=[
                    _tensor("enc_hidden_1", ["M", h]),
                    _tensor("enc_mlp_out", ["M", h]),
                ],
                outputs=[_tensor("enc_block_out", ["M", h])],
                attributes={"elementwise_kind": "add"},
            )
        )
        # ================= Decoder (prefill + decode) =================
        .add_node(
            SimNode(
                node_id="dec_input_norm",
                op_type=OpType.NORM,
                layer_group_id="decoder_layer",
                name="rms_norm",
                inputs=[_tensor("enc_block_out", ["M", h])],
                weights=[_tensor("norm_weight", [h])],
                outputs=[_tensor("dec_normed", ["M", h])],
                attributes={"norm_kind": "rmsnorm"},
            )
        )
        .add_node(
            SimNode(
                node_id="dec_wqkv_a",
                op_type=OpType.GEMM,
                layer_group_id="decoder_layer",
                name="low_rank_kv_down_proj",
                inputs=[_tensor("dec_normed", ["M", h])],
                weights=[_tensor("w_qkv_a", [h, rank], "fp8")],
                outputs=[_tensor("dec_kv_compressed", ["M", rank])],
                compute_dtype="fp8",
                attributes={"low_rank_kv": True, "kv_rank": 512},
            )
        )
        .add_node(
            SimNode(
                node_id="dec_q_b",
                op_type=OpType.GEMM,
                layer_group_id="decoder_layer",
                name="absorbed_q_up_proj",
                inputs=[_tensor("dec_kv_compressed", ["M", rank])],
                weights=[_tensor("q_b", [rank, h], "fp8")],
                outputs=[_tensor("dec_q_absorbed", ["M", h])],
                compute_dtype="fp8",
                attributes={"absorbed_q": True},
            )
        )
        .add_node(
            SimNode(
                node_id="dec_sparse_indexer",
                op_type=OpType.SPARSE_INDEXER,
                layer_group_id="decoder_layer",
                name="sparse_topk_indexer",
                inputs=[
                    _tensor("dec_q_absorbed", ["M", h]),
                    _tensor("dec_kv_compressed", ["M", rank]),
                ],
                outputs=[_tensor("dec_selected_indices", ["M", "TOP_K"], "int32")],
                attributes={"top_k": 2048, "indexer_kind": "mla_indexer"},
            )
        )
        .add_node(
            SimNode(
                node_id="dec_mla_attn",
                op_type=OpType.ATTENTION,
                layer_group_id="decoder_layer",
                name="mla_attention",
                inputs=[
                    _tensor("dec_q_absorbed", ["M", h]),
                    _tensor("dec_kv_compressed", ["M", rank]),
                    _tensor("shared_kv_cache", ["B", "S_ctx", "RANK + ROPE_DIM"]),
                    _tensor("dec_selected_indices", ["M", "TOP_K"], "int32"),
                ],
                outputs=[_tensor("dec_mla_out", ["M", h])],
                attributes={
                    "attention_kind": "mla",
                    "num_q_heads": 16,
                    "kv_lora_rank": 512,
                    "qk_rope_head_dim": 64,
                    "kv_share_source_layer": "encoder_layer",
                },
            )
        )
        .add_node(
            SimNode(
                node_id="dec_o_proj",
                op_type=OpType.GEMM,
                layer_group_id="decoder_layer",
                name="o_proj_gemm",
                inputs=[_tensor("dec_mla_out", ["M", h])],
                weights=[_tensor("w_o", [h, h], "fp8")],
                outputs=[_tensor("dec_attn_proj", ["M", h])],
                compute_dtype="fp8",
            )
        )
        .add_node(
            SimNode(
                node_id="dec_residual_1",
                op_type=OpType.ELEMENTWISE,
                layer_group_id="decoder_layer",
                name="residual_add",
                inputs=[
                    _tensor("enc_block_out", ["M", h]),
                    _tensor("dec_attn_proj", ["M", h]),
                ],
                outputs=[_tensor("dec_hidden_1", ["M", h])],
                attributes={"elementwise_kind": "add"},
            )
        )
        .add_node(
            SimNode(
                node_id="dec_moe_norm",
                op_type=OpType.NORM,
                layer_group_id="decoder_layer",
                name="rms_norm_moe",
                inputs=[_tensor("dec_hidden_1", ["M", h])],
                weights=[_tensor("norm_weight", [h])],
                outputs=[_tensor("dec_moe_input", ["M", h])],
                attributes={"norm_kind": "rmsnorm"},
            )
        )
        .add_node(
            SimNode(
                node_id="dec_moe_router",
                op_type=OpType.MOE_ROUTER,
                layer_group_id="decoder_layer",
                name="topk_router",
                inputs=[_tensor("dec_moe_input", ["M", h])],
                weights=[_tensor("router_weight", [h, "N_ROUTED_EXPERTS"])],
                outputs=[
                    _tensor("dec_routing_weights", ["M", "TOP_K"]),
                    _tensor("dec_expert_indices", ["M", "TOP_K"], "int32"),
                ],
                attributes={
                    "top_k": 2,
                    "n_routed_experts": 8,
                    "n_shared_experts": 1,
                    "routing_strategy": "softmax_topk",
                },
            )
        )
        # ---- EP: all_to_all dispatch of tokens to their owning experts ----
        .add_node(
            SimNode(
                node_id="dec_ep_dispatch",
                op_type=OpType.COLLECTIVE,
                layer_group_id="decoder_layer",
                name="ep_all_to_all_dispatch",
                inputs=[_tensor("dec_moe_input", ["M", h])],
                outputs=[_tensor("dec_dispatched_tokens", ["M", h])],
                attributes={
                    "collective_kind": "all_to_all",
                    "ep_size": 8,
                    "phase": "dispatch",
                },
            )
        )
        .add_node(
            SimNode(
                node_id="dec_grouped_experts",
                op_type=OpType.GROUPED_GEMM,
                layer_group_id="decoder_layer",
                name="routed_experts_grouped_gemm",
                inputs=[
                    _tensor("dec_dispatched_tokens", ["M", h]),
                    _tensor("dec_expert_indices", ["M", "TOP_K"], "int32"),
                    _tensor("dec_routing_weights", ["M", "TOP_K"]),
                ],
                weights=[_tensor("expert_weights", ["N_ROUTED_EXPERTS", h, 5632], "fp4")],
                outputs=[_tensor("dec_routed_local", ["M", h])],
                compute_dtype="fp4",
                attributes={"n_routed_experts": 8, "top_k": 2, "grouped": "expert_parallel"},
            )
        )
        # ---- EP: all_to_all combine of per-expert partial results ----
        .add_node(
            SimNode(
                node_id="dec_ep_combine",
                op_type=OpType.COLLECTIVE,
                layer_group_id="decoder_layer",
                name="ep_all_to_all_combine",
                inputs=[_tensor("dec_routed_local", ["M", h])],
                outputs=[_tensor("dec_routed_out", ["M", h])],
                attributes={
                    "collective_kind": "all_to_all",
                    "ep_size": 8,
                    "phase": "combine",
                },
            )
        )
        .add_node(
            SimNode(
                node_id="dec_shared_expert",
                op_type=OpType.GEMM,
                layer_group_id="decoder_layer",
                name="shared_expert_gemm",
                inputs=[_tensor("dec_moe_input", ["M", h])],
                weights=[_tensor("shared_expert_weights", [h, 2 * 5632], "fp8")],
                outputs=[_tensor("dec_shared_out", ["M", h])],
                compute_dtype="fp8",
                attributes={"n_shared_experts": 1},
            )
        )
        .add_node(
            SimNode(
                node_id="dec_moe_combine",
                op_type=OpType.ELEMENTWISE,
                layer_group_id="decoder_layer",
                name="moe_combine",
                inputs=[
                    _tensor("dec_routed_out", ["M", h]),
                    _tensor("dec_shared_out", ["M", h]),
                ],
                outputs=[_tensor("dec_moe_out", ["M", h])],
                attributes={"elementwise_kind": "add"},
            )
        )
        .add_node(
            SimNode(
                node_id="dec_residual_2",
                op_type=OpType.ELEMENTWISE,
                layer_group_id="decoder_layer",
                name="residual_add_moe",
                inputs=[_tensor("dec_hidden_1", ["M", h]), _tensor("dec_moe_out", ["M", h])],
                outputs=[_tensor("dec_block_out", ["M", h])],
                attributes={"elementwise_kind": "add"},
            )
        )
        # ================= Head =================
        .add_node(
            SimNode(
                node_id="final_norm",
                op_type=OpType.NORM,
                layer_group_id="lm_head_group",
                name="final_rms_norm",
                inputs=[_tensor("dec_block_out", ["M", h])],
                weights=[_tensor("norm_weight", [h])],
                outputs=[_tensor("final_hidden", ["M", h])],
                attributes={"norm_kind": "rmsnorm"},
            )
        )
        .add_node(
            SimNode(
                node_id="lm_head",
                op_type=OpType.LM_HEAD,
                layer_group_id="lm_head_group",
                name="lm_head",
                inputs=[_tensor("final_hidden", ["M", h])],
                weights=[_tensor("w_lm_head", [h, "V"], "fp8")],
                outputs=[_tensor("logits", ["M", "V"])],
                compute_dtype="fp8",
            )
        )
        # ---- Edges ----
        .connect("embed", "enc_input_norm", tensor_name="hidden")
        .connect("enc_input_norm", "enc_wqkv_a", tensor_name="enc_normed")
        .connect("enc_wqkv_a", "enc_q_b", tensor_name="kv_compressed")
        .connect("enc_q_b", "enc_sparse_indexer", tensor_name="q_absorbed")
        .connect("enc_sparse_indexer", "enc_mla_attn", edge_kind="control",
                 tensor_name="selected_indices")
        .connect("enc_q_b", "enc_mla_attn", tensor_name="q_absorbed")
        .connect("enc_input_norm", "enc_swa_attn", tensor_name="enc_normed")
        .connect("enc_mla_attn", "enc_attn_merge", tensor_name="mla_out")
        .connect("enc_swa_attn", "enc_attn_merge", tensor_name="swa_out")
        .connect("enc_attn_merge", "enc_o_proj", tensor_name="enc_attn_out")
        .connect("enc_o_proj", "enc_residual_1", tensor_name="enc_attn_proj")
        .connect("enc_residual_1", "enc_mlp_norm", tensor_name="enc_hidden_1")
        .connect("enc_mlp_norm", "enc_gate_up", tensor_name="enc_normed_mlp")
        .connect("enc_gate_up", "enc_silu", tensor_name="enc_gate_up")
        .connect("enc_silu", "enc_down", tensor_name="enc_act")
        .connect("enc_down", "enc_residual_2", tensor_name="enc_mlp_out")
        .connect("enc_residual_2", "dec_input_norm", tensor_name="enc_block_out")
        .connect("dec_input_norm", "dec_wqkv_a", tensor_name="dec_normed")
        .connect("dec_wqkv_a", "dec_q_b", tensor_name="dec_kv_compressed")
        .connect("dec_q_b", "dec_sparse_indexer", tensor_name="dec_q_absorbed")
        .connect("dec_sparse_indexer", "dec_mla_attn", edge_kind="control",
                 tensor_name="dec_selected_indices")
        .connect("dec_q_b", "dec_mla_attn", tensor_name="dec_q_absorbed")
        # Cross-layer KV reuse: decoder MLA consumes the encoder MLA KV cache.
        .connect("enc_mla_attn", "dec_mla_attn", edge_kind="kv_share",
                 tensor_name="shared_kv_cache")
        .connect("dec_mla_attn", "dec_o_proj", tensor_name="dec_mla_out")
        .connect("dec_o_proj", "dec_residual_1", tensor_name="dec_attn_proj")
        .connect("dec_residual_1", "dec_moe_norm", tensor_name="dec_hidden_1")
        .connect("dec_moe_norm", "dec_moe_router", tensor_name="dec_moe_input")
        .connect("dec_moe_norm", "dec_ep_dispatch", tensor_name="dec_moe_input")
        .connect("dec_ep_dispatch", "dec_grouped_experts", tensor_name="dec_dispatched_tokens")
        .connect("dec_moe_norm", "dec_shared_expert", tensor_name="dec_moe_input")
        .connect("dec_moe_router", "dec_grouped_experts", edge_kind="control")
        .connect("dec_grouped_experts", "dec_ep_combine", tensor_name="dec_routed_local")
        .connect("dec_ep_combine", "dec_moe_combine", tensor_name="dec_routed_out")
        .connect("dec_shared_expert", "dec_moe_combine", tensor_name="dec_shared_out")
        .connect("dec_moe_combine", "dec_residual_2", tensor_name="dec_moe_out")
        .connect("dec_residual_2", "final_norm", tensor_name="dec_block_out")
        .connect("final_norm", "lm_head", tensor_name="final_hidden")
        .build()
    )

    graph.symbolic_dims = {
        "M": "M",
        "B": "B",
        "S_ctx": "S_ctx",
        "H": 2048,
        "RANK": 512,
        "ROPE_DIM": 64,  # qk_rope_head_dim: MLA latent cache is [B, S_ctx, RANK + ROPE_DIM]
        "V": 32000,
        "TOP_K": 2048,
        "N_ROUTED_EXPERTS": 8,
        "ep_size": 8,
    }
    return graph


# --------------------------------------------------------------------------- #
# Optional tiny PyTorch counterpart                                         #
# --------------------------------------------------------------------------- #
if HAS_TORCH:

    class _RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.eps = eps

        def forward(self, x):
            var = x.pow(2).mean(-1, keepdim=True)
            return x * torch.rsqrt(var + self.eps) * self.weight

    class _CompressedAttention(nn.Module):
        """Low-rank KV compression + absorbed q, with optional SWA / sparse top-k."""

        def __init__(self, hidden_size: int, n_heads: int, kv_rank: int,
                     sparse_top_k: int | None = None, window: int | None = None) -> None:
            super().__init__()
            self.n_heads = n_heads
            self.head_dim = hidden_size // n_heads
            self.sparse_top_k = sparse_top_k
            self.window = window
            self.wqkv_a = nn.Linear(hidden_size, kv_rank, bias=False)
            self.q_b = nn.Linear(kv_rank, hidden_size, bias=False)
            self.kv_b = nn.Linear(kv_rank, 2 * hidden_size, bias=False)
            self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.indexer = nn.Linear(kv_rank, 1, bias=False)

        def forward(self, x):
            b, s, _ = x.shape
            comp = self.wqkv_a(x)
            q = self.q_b(comp)
            kv = self.kv_b(comp)
            q = q.view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
            k, v = kv.chunk(2, dim=-1)
            k = k.view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
            v = v.view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-1, -2)) / (self.head_dim ** 0.5)
            causal = torch.triu(
                torch.ones(s, s, dtype=torch.bool, device=x.device), diagonal=1
            )
            scores = scores.masked_fill(causal, float("-inf"))
            if self.window is not None:
                pos = torch.arange(s, device=x.device)
                far = (pos.view(1, s) - pos.view(s, 1)).abs() > self.window
                scores = scores.masked_fill(far.view(1, 1, s, s), float("-inf"))
            if self.sparse_top_k is not None and self.sparse_top_k < s:
                idx_scores = self.indexer(comp).squeeze(-1)  # [B, S]
                topk_idx = torch.topk(idx_scores, self.sparse_top_k, dim=-1).indices
                pos = torch.arange(s, device=x.device)
                selected = (pos.view(1, 1, s) == topk_idx.unsqueeze(-1)).any(dim=1)
                eye = torch.eye(s, dtype=torch.bool, device=x.device).view(1, s, s)
                allowed = selected.view(b, 1, 1, s) | eye
                scores = scores.masked_fill(~allowed, float("-inf"))
            out = torch.matmul(torch.softmax(scores, dim=-1), v)
            out = out.transpose(1, 2).contiguous().view(b, s, self.n_heads * self.head_dim)
            return self.o_proj(out)

    class _SwiGLU(nn.Module):
        def __init__(self, hidden_size: int, intermediate_size: int) -> None:
            super().__init__()
            self.gate_up_proj = nn.Linear(hidden_size, 2 * intermediate_size, bias=False)
            self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

        def forward(self, x):
            gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
            return self.down_proj(torch.nn.functional.silu(gate) * up)

    class _TopKMoE(nn.Module):
        def __init__(self, hidden_size: int, intermediate_size: int,
                     n_experts: int, top_k: int) -> None:
            super().__init__()
            self.top_k = top_k
            self.router = nn.Linear(hidden_size, n_experts, bias=False)
            self.experts = nn.ModuleList(
                [_SwiGLU(hidden_size, intermediate_size) for _ in range(n_experts)]
            )
            self.shared_expert = _SwiGLU(hidden_size, intermediate_size)

        def forward(self, x):
            b, s, h = x.shape
            flat = x.reshape(b * s, h)
            scores = torch.softmax(self.router(flat), dim=-1)
            topk_w, topk_idx = torch.topk(scores, self.top_k, dim=-1)
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
            expert_outs = torch.stack([e(flat) for e in self.experts], dim=1)
            gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, h)
            routed = torch.gather(expert_outs, 1, gather_idx)
            routed = (routed * topk_w.unsqueeze(-1)).sum(dim=1)
            return (routed + self.shared_expert(flat)).reshape(b, s, h)

    class _EncoderLayer(nn.Module):
        def __init__(self, cfg) -> None:
            super().__init__()
            self.input_norm = _RMSNorm(cfg["hidden_size"])
            self.mla = _CompressedAttention(
                cfg["hidden_size"], cfg["n_heads"], cfg["kv_rank"],
                sparse_top_k=cfg["sparse_top_k"],
            )
            self.swa = _CompressedAttention(
                cfg["hidden_size"], cfg["n_heads"], cfg["kv_rank"],
                window=cfg["swa_window"],
            )
            self.mlp_norm = _RMSNorm(cfg["hidden_size"])
            self.mlp = _SwiGLU(cfg["hidden_size"], cfg["intermediate_size"])

        def forward(self, x):
            h = self.input_norm(x)
            x = x + 0.5 * (self.mla(h) + self.swa(h))
            x = x + self.mlp(self.mlp_norm(x))
            return x

    class _DecoderLayer(nn.Module):
        def __init__(self, cfg) -> None:
            super().__init__()
            self.input_norm = _RMSNorm(cfg["hidden_size"])
            self.mla = _CompressedAttention(
                cfg["hidden_size"], cfg["n_heads"], cfg["kv_rank"],
                sparse_top_k=cfg["sparse_top_k"],
            )
            self.moe_norm = _RMSNorm(cfg["hidden_size"])
            self.moe = _TopKMoE(
                cfg["hidden_size"], cfg["intermediate_size"],
                cfg["n_routed_experts"], cfg["top_k"],
            )

        def forward(self, x):
            x = x + self.mla(self.input_norm(x))
            x = x + self.moe(self.moe_norm(x))
            return x

    class MiniMLASparse(nn.Module):
        """Tiny hybrid encoder/decoder model mirrored by :func:`build_simgraph`."""

        def __init__(self, config=None) -> None:
            super().__init__()
            cfg = dict(DEFAULT_CONFIG)
            if config:
                cfg.update(config)
            self.config = cfg
            self.embed = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
            self.encoder_layers = nn.ModuleList(
                [_EncoderLayer(cfg) for _ in range(cfg["n_encoder_layers"])]
            )
            self.decoder_layers = nn.ModuleList(
                [_DecoderLayer(cfg) for _ in range(cfg["n_decoder_layers"])]
            )
            self.final_norm = _RMSNorm(cfg["hidden_size"])
            self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)

        def forward(self, input_ids):
            x = self.embed(input_ids)
            for layer in self.encoder_layers:
                x = layer(x)
            for layer in self.decoder_layers:
                x = layer(x)
            return self.lm_head(self.final_norm(x))


def build_torch_module():
    if not HAS_TORCH:
        return None
    torch.manual_seed(0)
    model = MiniMLASparse()
    model.eval()
    return model


def build_dummy_inputs():
    if not HAS_TORCH:
        return None
    cfg = DEFAULT_CONFIG
    return {
        "input_ids": torch.randint(
            0, cfg["vocab_size"], (cfg["batch_size"], cfg["seq_len"])
        )
    }
