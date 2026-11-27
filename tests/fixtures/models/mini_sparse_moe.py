"""Mini Sparse MoE Transformer structural reference fixture (Milestone M2-04).

Topology: Embedding -> [RMSNorm -> GQA Attention -> O-proj -> residual -> RMSNorm
-> Top-K MoE Router -> 8 routed experts (GroupedGEMM, top-2) + 1 shared expert
GEMM -> combine -> residual] x 2 -> final norm -> LM Head.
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


GRAPH_ID = "mini_sparse_moe"
DEFAULT_CONFIG = {
    "vocab_size": 128,
    "hidden_size": 64,
    "n_layers": 2,
    "n_heads": 4,
    "n_kv_heads": 2,
    "intermediate_size": 128,
    "n_routed_experts": 8,
    "top_k": 2,
    "n_shared_experts": 1,
    "batch_size": 2,
    "seq_len": 8,
}


def _tensor(name: str, shape: list[int | str], dtype: str = "bf16") -> TensorMeta:
    return TensorMeta(name=name, shape=shape, dtype=dtype)


def build_simgraph() -> SimGraph:
    h = "H"
    qkv = "QKV_DIM"

    graph = (
        SpecGraphBuilder(GRAPH_ID, model_name="Mini Sparse MoE")
        .add_layer_group(
            LayerGroup(group_id="decoder_layer", repeat=2, stage="decoder",
                       display_name="Sparse MoE Block")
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
        # ---- Attention half of the repeated MoE decoder block ----
        .add_node(
            SimNode(
                node_id="dec_input_norm",
                op_type=OpType.NORM,
                layer_group_id="decoder_layer",
                name="rms_norm",
                inputs=[_tensor("hidden", ["M", h])],
                weights=[_tensor("norm_weight", [h])],
                outputs=[_tensor("normed", ["M", h])],
                attributes={"norm_kind": "rmsnorm"},
            )
        )
        .add_node(
            SimNode(
                node_id="dec_qkv_proj",
                op_type=OpType.GEMM,
                layer_group_id="decoder_layer",
                name="qkv_gemm",
                inputs=[_tensor("normed", ["M", h])],
                weights=[_tensor("w_qkv", [h, qkv], "fp8")],
                outputs=[_tensor("qkv", ["M", qkv])],
                compute_dtype="fp8",
            )
        )
        .add_node(
            SimNode(
                node_id="dec_gqa_attn",
                op_type=OpType.ATTENTION,
                layer_group_id="decoder_layer",
                name="gqa_attention",
                inputs=[_tensor("qkv", ["M", qkv]), _tensor("kv_cache", ["B", "S_ctx", "KV_DIM"])],
                outputs=[_tensor("attn_out", ["M", h])],
                attributes={
                    "attention_kind": "gqa",
                    "num_q_heads": 16,
                    "num_kv_heads": 4,
                    "head_dim": 128,
                },
            )
        )
        .add_node(
            SimNode(
                node_id="dec_o_proj",
                op_type=OpType.GEMM,
                layer_group_id="decoder_layer",
                name="o_proj_gemm",
                inputs=[_tensor("attn_out", ["M", h])],
                weights=[_tensor("w_o", [h, h], "fp8")],
                outputs=[_tensor("attn_proj", ["M", h])],
                compute_dtype="fp8",
            )
        )
        .add_node(
            SimNode(
                node_id="dec_residual_1",
                op_type=OpType.ELEMENTWISE,
                layer_group_id="decoder_layer",
                name="residual_add",
                inputs=[_tensor("hidden", ["M", h]), _tensor("attn_proj", ["M", h])],
                outputs=[_tensor("hidden_1", ["M", h])],
                attributes={"elementwise_kind": "add"},
            )
        )
        # ---- MoE half of the repeated decoder block ----
        .add_node(
            SimNode(
                node_id="dec_moe_norm",
                op_type=OpType.NORM,
                layer_group_id="decoder_layer",
                name="rms_norm_moe",
                inputs=[_tensor("hidden_1", ["M", h])],
                weights=[_tensor("norm_weight", [h])],
                outputs=[_tensor("moe_input", ["M", h])],
                attributes={"norm_kind": "rmsnorm"},
            )
        )
        .add_node(
            SimNode(
                node_id="dec_moe_router",
                op_type=OpType.MOE_ROUTER,
                layer_group_id="decoder_layer",
                name="topk_router",
                inputs=[_tensor("moe_input", ["M", h])],
                weights=[_tensor("router_weight", [h, "N_ROUTED_EXPERTS"])],
                outputs=[
                    _tensor("routing_weights", ["M", "TOP_K"]),
                    _tensor("expert_indices", ["M", "TOP_K"], "int32"),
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
                inputs=[_tensor("moe_input", ["M", h])],
                outputs=[_tensor("dispatched_tokens", ["M", h])],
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
                    _tensor("dispatched_tokens", ["M", h]),
                    _tensor("expert_indices", ["M", "TOP_K"], "int32"),
                    _tensor("routing_weights", ["M", "TOP_K"]),
                ],
                weights=[_tensor("expert_weights", ["N_ROUTED_EXPERTS", h, 5632], "fp4")],
                outputs=[_tensor("routed_local", ["M", h])],
                compute_dtype="fp4",
                attributes={
                    "n_routed_experts": 8,
                    "top_k": 2,
                    "grouped": "expert_parallel",
                },
            )
        )
        # ---- EP: all_to_all combine of per-expert partial results ----
        .add_node(
            SimNode(
                node_id="dec_ep_combine",
                op_type=OpType.COLLECTIVE,
                layer_group_id="decoder_layer",
                name="ep_all_to_all_combine",
                inputs=[_tensor("routed_local", ["M", h])],
                outputs=[_tensor("routed_out", ["M", h])],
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
                inputs=[_tensor("moe_input", ["M", h])],
                weights=[_tensor("shared_expert_weights", [h, 2 * 5632], "fp8")],
                outputs=[_tensor("shared_out", ["M", h])],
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
                    _tensor("routed_out", ["M", h]),
                    _tensor("shared_out", ["M", h]),
                ],
                outputs=[_tensor("moe_out", ["M", h])],
                attributes={"elementwise_kind": "add"},
            )
        )
        .add_node(
            SimNode(
                node_id="dec_residual_2",
                op_type=OpType.ELEMENTWISE,
                layer_group_id="decoder_layer",
                name="residual_add_moe",
                inputs=[_tensor("hidden_1", ["M", h]), _tensor("moe_out", ["M", h])],
                outputs=[_tensor("block_out", ["M", h])],
                attributes={"elementwise_kind": "add"},
            )
        )
        # ---- Head ----
        .add_node(
            SimNode(
                node_id="final_norm",
                op_type=OpType.NORM,
                layer_group_id="lm_head_group",
                name="final_rms_norm",
                inputs=[_tensor("block_out", ["M", h])],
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
        .connect("embed", "dec_input_norm", tensor_name="hidden")
        .connect("dec_input_norm", "dec_qkv_proj", tensor_name="normed")
        .connect("dec_qkv_proj", "dec_gqa_attn", tensor_name="qkv")
        .connect("dec_gqa_attn", "dec_o_proj", tensor_name="attn_out")
        .connect("dec_o_proj", "dec_residual_1", tensor_name="attn_proj")
        .connect("dec_residual_1", "dec_moe_norm", tensor_name="hidden_1")
        .connect("dec_moe_norm", "dec_moe_router", tensor_name="moe_input")
        .connect("dec_moe_norm", "dec_ep_dispatch", tensor_name="moe_input")
        .connect("dec_ep_dispatch", "dec_grouped_experts", tensor_name="dispatched_tokens")
        .connect("dec_moe_norm", "dec_shared_expert", tensor_name="moe_input")
        .connect("dec_moe_router", "dec_grouped_experts", edge_kind="control")
        .connect("dec_grouped_experts", "dec_ep_combine", tensor_name="routed_local")
        .connect("dec_ep_combine", "dec_moe_combine", tensor_name="routed_out")
        .connect("dec_shared_expert", "dec_moe_combine", tensor_name="shared_out")
        .connect("dec_moe_combine", "dec_residual_2", tensor_name="moe_out")
        .connect("dec_residual_2", "final_norm", tensor_name="block_out")
        .connect("final_norm", "lm_head", tensor_name="final_hidden")
        .build()
    )

    graph.symbolic_dims = {
        "M": "M",
        "B": "B",
        "S_ctx": "S_ctx",
        "H": 2048,
        "QKV_DIM": 3072,
        "KV_DIM": 1024,  # 2 (K, V) * num_kv_heads (4) * head_dim (128)
        "V": 32000,
        "N_ROUTED_EXPERTS": 8,
        "TOP_K": 2,
        "n_shared_experts": 1,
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

    class _GQAAttention(nn.Module):
        def __init__(self, hidden_size: int, n_heads: int, n_kv_heads: int) -> None:
            super().__init__()
            self.n_heads = n_heads
            self.n_kv_heads = n_kv_heads
            self.head_dim = hidden_size // n_heads
            qkv_dim = (n_heads + 2 * n_kv_heads) * self.head_dim
            self.qkv_proj = nn.Linear(hidden_size, qkv_dim, bias=False)
            self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        def forward(self, x):
            b, s, _ = x.shape
            qkv = self.qkv_proj(x)
            q_dim = self.n_heads * self.head_dim
            kv_dim = self.n_kv_heads * self.head_dim
            q, k, v = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)
            q = q.view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
            k = k.view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = v.view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
            repeat = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
            scores = torch.matmul(q, k.transpose(-1, -2)) / (self.head_dim ** 0.5)
            causal = torch.triu(
                torch.ones(s, s, dtype=torch.bool, device=x.device), diagonal=1
            )
            scores = scores.masked_fill(causal, float("-inf"))
            out = torch.matmul(torch.softmax(scores, dim=-1), v)
            out = out.transpose(1, 2).contiguous().view(b, s, self.n_heads * self.head_dim)
            return self.o_proj(out)

    class _Expert(nn.Module):
        def __init__(self, hidden_size: int, intermediate_size: int) -> None:
            super().__init__()
            self.gate_up_proj = nn.Linear(hidden_size, 2 * intermediate_size, bias=False)
            self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

        def forward(self, x):
            gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
            return self.down_proj(torch.nn.functional.silu(gate) * up)

    class _TopKMoE(nn.Module):
        """Vectorised top-k routed experts + one shared expert (FX friendly)."""

        def __init__(self, hidden_size: int, intermediate_size: int,
                     n_experts: int, top_k: int) -> None:
            super().__init__()
            self.top_k = top_k
            self.router = nn.Linear(hidden_size, n_experts, bias=False)
            self.experts = nn.ModuleList(
                [_Expert(hidden_size, intermediate_size) for _ in range(n_experts)]
            )
            self.shared_expert = _Expert(hidden_size, intermediate_size)

        def forward(self, x):
            b, s, h = x.shape
            flat = x.reshape(b * s, h)
            scores = torch.softmax(self.router(flat), dim=-1)
            topk_w, topk_idx = torch.topk(scores, self.top_k, dim=-1)
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
            # Static, unrolled expert computation keeps the graph FX-traceable.
            expert_outs = torch.stack([expert(flat) for expert in self.experts], dim=1)
            gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, h)
            routed = torch.gather(expert_outs, 1, gather_idx)
            routed = (routed * topk_w.unsqueeze(-1)).sum(dim=1)
            shared = self.shared_expert(flat)
            return (routed + shared).reshape(b, s, h)

    class _MoEDecoderLayer(nn.Module):
        def __init__(self, cfg) -> None:
            super().__init__()
            self.input_norm = _RMSNorm(cfg["hidden_size"])
            self.attn = _GQAAttention(
                cfg["hidden_size"], cfg["n_heads"], cfg["n_kv_heads"]
            )
            self.moe_norm = _RMSNorm(cfg["hidden_size"])
            self.moe = _TopKMoE(
                cfg["hidden_size"],
                cfg["intermediate_size"],
                cfg["n_routed_experts"],
                cfg["top_k"],
            )

        def forward(self, x):
            x = x + self.attn(self.input_norm(x))
            x = x + self.moe(self.moe_norm(x))
            return x

    class MiniSparseMoE(nn.Module):
        """Tiny 2-layer Sparse MoE model mirrored by :func:`build_simgraph`."""

        def __init__(self, config=None) -> None:
            super().__init__()
            cfg = dict(DEFAULT_CONFIG)
            if config:
                cfg.update(config)
            self.config = cfg
            self.embed = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
            self.layers = nn.ModuleList(
                [_MoEDecoderLayer(cfg) for _ in range(cfg["n_layers"])]
            )
            self.final_norm = _RMSNorm(cfg["hidden_size"])
            self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)

        def forward(self, input_ids):
            x = self.embed(input_ids)
            for layer in self.layers:
                x = layer(x)
            return self.lm_head(self.final_norm(x))


def build_torch_module():
    if not HAS_TORCH:
        return None
    torch.manual_seed(0)
    model = MiniSparseMoE()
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
