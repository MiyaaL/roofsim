"""Mini Multimodal VLM structural reference fixture (Milestone M2-04).

Multi-stage heterogeneous topology:

* ``vision`` stage: 2-layer ViT (patch-embed -> [norm -> MHA -> residual ->
  norm -> GeLU MLP -> residual] x 2),
* an Aligner / projector mapping vision features into the text embedding space,
* a multimodal concatenation of vision + text tokens,
* ``decoder`` stage: 2-layer GQA LLM backbone,
* ``head`` stage: final norm + LM head.

Phase gating (#37, ``docs/ARCHITECTURE.md`` §3): the image is encoded once, at
prefill.  The patch embedding (``vit_prefix``), the ViT stack (``vit_layer``)
and the aligner (``vision_aligner``) are layer groups with
``active_in_phases=["prefill"]``; the two ``repeat=1`` groups exist purely as
phase blocks.  ``text_embed`` and ``multimodal_concat`` stay ungrouped and are
therefore active in every phase.  A decode step carries no new image, so it
must bind ``M_vis = 0``: the vision half of the concat (and of every
``M_vis+M`` decoder activation) is then 0 bytes.  Like any layer group, a
``repeat=1`` phase block is also a pipeline-stage boundary, so the fixture has
four PP boundaries instead of two.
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


GRAPH_ID = "mini_vlm"
DEFAULT_CONFIG = {
    "vocab_size": 128,
    "text_hidden_size": 64,
    "vision_hidden_size": 32,
    "n_vision_layers": 2,
    "n_decoder_layers": 2,
    "n_heads": 4,
    "n_kv_heads": 2,
    "vision_heads": 4,
    "intermediate_size": 128,
    "image_size": 32,
    "patch_size": 8,
    "batch_size": 1,
    "seq_len": 8,
}


def _tensor(name: str, shape: list[int | str], dtype: str = "bf16") -> TensorMeta:
    return TensorMeta(name=name, shape=shape, dtype=dtype)


def build_simgraph() -> SimGraph:
    h = "H"
    vis_h = "VIS_H"
    qkv = "QKV_DIM"

    graph = (
        SpecGraphBuilder(GRAPH_ID, model_name="Mini Multimodal VLM")
        # Phase gating (#37): the image is encoded once, at prefill.  Phase
        # membership is declared only through ``LayerGroup.active_in_phases``, so
        # the ungrouped-looking vision prefix / suffix are wrapped in ``repeat=1``
        # prefill-only "phase blocks" and the ViT stack is gated likewise.
        .add_layer_group(
            LayerGroup(group_id="vit_prefix", repeat=1, stage="vision",
                       display_name="ViT Patch Embedding",
                       active_in_phases=["prefill"])
        )
        .add_layer_group(
            LayerGroup(group_id="vit_layer", repeat=2, stage="vision",
                       display_name="ViT Encoder Block",
                       active_in_phases=["prefill"])
        )
        .add_layer_group(
            LayerGroup(group_id="vision_aligner", repeat=1, stage="vision",
                       display_name="Multimodal Aligner",
                       active_in_phases=["prefill"])
        )
        .add_layer_group(
            LayerGroup(group_id="decoder_layer", repeat=2, stage="decoder",
                       display_name="LLM Decoder Block")
        )
        .add_layer_group(
            LayerGroup(group_id="lm_head_group", repeat=1, stage="head",
                       display_name="LM Head")
        )
        # ---- Vision input ----
        .add_node(
            SimNode(
                node_id="vit_patch_embed",
                layer_group_id="vit_prefix",
                op_type=OpType.GEMM,
                name="patch_embed_conv_proj",
                inputs=[_tensor("pixel_values", ["B", 3, "IMG", "IMG"])],
                weights=[_tensor("patch_weight", ["PATCH_DIM", vis_h])],
                outputs=[_tensor("vision_tokens", ["M_vis", vis_h])],
                attributes={"patch_size": 14, "image_height": 336, "image_width": 336},
            )
        )
        # ---- Repeated ViT block ----
        .add_node(
            SimNode(
                node_id="vit_norm_1",
                op_type=OpType.NORM,
                layer_group_id="vit_layer",
                name="layer_norm",
                inputs=[_tensor("vision_tokens", ["M_vis", vis_h])],
                weights=[_tensor("norm_weight", [vis_h]), _tensor("norm_bias", [vis_h])],
                outputs=[_tensor("vit_normed", ["M_vis", vis_h])],
                attributes={"norm_kind": "layernorm"},
            )
        )
        .add_node(
            SimNode(
                node_id="vit_qkv",
                op_type=OpType.GEMM,
                layer_group_id="vit_layer",
                name="qkv_gemm",
                inputs=[_tensor("vit_normed", ["M_vis", vis_h])],
                weights=[_tensor("w_qkv", [vis_h, f"3 * {vis_h}"], "fp8")],
                outputs=[_tensor("vit_qkv", ["M_vis", f"3 * {vis_h}"])],
                compute_dtype="fp8",
            )
        )
        .add_node(
            SimNode(
                node_id="vit_attn",
                op_type=OpType.ATTENTION,
                layer_group_id="vit_layer",
                name="bidirectional_attention",
                inputs=[_tensor("vit_qkv", ["M_vis", f"3 * {vis_h}"])],
                outputs=[_tensor("vit_attn_out", ["M_vis", vis_h])],
                attributes={
                    "attention_kind": "mha",
                    "num_q_heads": 16,
                    "num_kv_heads": 16,
                    "head_dim": 64,
                    "causal": False,
                },
            )
        )
        .add_node(
            SimNode(
                node_id="vit_o_proj",
                op_type=OpType.GEMM,
                layer_group_id="vit_layer",
                name="o_proj_gemm",
                inputs=[_tensor("vit_attn_out", ["M_vis", vis_h])],
                weights=[_tensor("w_o", [vis_h, vis_h], "fp8")],
                outputs=[_tensor("vit_attn_proj", ["M_vis", vis_h])],
                compute_dtype="fp8",
            )
        )
        .add_node(
            SimNode(
                node_id="vit_residual_1",
                op_type=OpType.ELEMENTWISE,
                layer_group_id="vit_layer",
                name="residual_add",
                inputs=[
                    _tensor("vision_tokens", ["M_vis", vis_h]),
                    _tensor("vit_attn_proj", ["M_vis", vis_h]),
                ],
                outputs=[_tensor("vit_hidden_1", ["M_vis", vis_h])],
                attributes={"elementwise_kind": "add"},
            )
        )
        .add_node(
            SimNode(
                node_id="vit_norm_2",
                op_type=OpType.NORM,
                layer_group_id="vit_layer",
                name="layer_norm_mlp",
                inputs=[_tensor("vit_hidden_1", ["M_vis", vis_h])],
                weights=[_tensor("norm_weight", [vis_h]), _tensor("norm_bias", [vis_h])],
                outputs=[_tensor("vit_normed_mlp", ["M_vis", vis_h])],
                attributes={"norm_kind": "layernorm"},
            )
        )
        .add_node(
            SimNode(
                node_id="vit_fc1",
                op_type=OpType.GEMM,
                layer_group_id="vit_layer",
                name="mlp_fc1",
                inputs=[_tensor("vit_normed_mlp", ["M_vis", vis_h])],
                weights=[_tensor("w_fc1", [vis_h, 4 * 1024], "fp8")],
                outputs=[_tensor("vit_fc1_out", ["M_vis", 4 * 1024])],
                compute_dtype="fp8",
            )
        )
        .add_node(
            SimNode(
                node_id="vit_gelu",
                op_type=OpType.ACTIVATION,
                layer_group_id="vit_layer",
                name="gelu",
                inputs=[_tensor("vit_fc1_out", ["M_vis", 4 * 1024])],
                outputs=[_tensor("vit_act", ["M_vis", 4 * 1024])],
                attributes={"activation_kind": "gelu"},
            )
        )
        .add_node(
            SimNode(
                node_id="vit_fc2",
                op_type=OpType.GEMM,
                layer_group_id="vit_layer",
                name="mlp_fc2",
                inputs=[_tensor("vit_act", ["M_vis", 4 * 1024])],
                weights=[_tensor("w_fc2", [4 * 1024, vis_h], "fp8")],
                outputs=[_tensor("vit_mlp_out", ["M_vis", vis_h])],
                compute_dtype="fp8",
            )
        )
        .add_node(
            SimNode(
                node_id="vit_residual_2",
                op_type=OpType.ELEMENTWISE,
                layer_group_id="vit_layer",
                name="residual_add_mlp",
                inputs=[
                    _tensor("vit_hidden_1", ["M_vis", vis_h]),
                    _tensor("vit_mlp_out", ["M_vis", vis_h]),
                ],
                outputs=[_tensor("vit_block_out", ["M_vis", vis_h])],
                attributes={"elementwise_kind": "add"},
            )
        )
        # ---- Aligner / projector ----
        .add_node(
            SimNode(
                node_id="aligner_proj",
                layer_group_id="vision_aligner",
                op_type=OpType.GEMM,
                name="multimodal_aligner_proj",
                inputs=[_tensor("vit_block_out", ["M_vis", vis_h])],
                weights=[_tensor("aligner_weight", [vis_h, h], "fp8")],
                outputs=[_tensor("vision_embeds", ["M_vis", h])],
                compute_dtype="fp8",
                attributes={"projector_kind": "mlp2x"},
            )
        )
        .add_node(
            SimNode(
                node_id="aligner_norm",
                layer_group_id="vision_aligner",
                op_type=OpType.NORM,
                name="aligner_norm",
                inputs=[_tensor("vision_embeds", ["M_vis", h])],
                weights=[_tensor("norm_weight", [h])],
                outputs=[_tensor("vision_embeds_normed", ["M_vis", h])],
                attributes={"norm_kind": "rmsnorm"},
            )
        )
        # ---- Text embedding + multimodal concat ----
        .add_node(
            SimNode(
                node_id="text_embed",
                op_type=OpType.EMBEDDING,
                name="token_embedding",
                inputs=[_tensor("input_ids", ["M"], "int32")],
                weights=[_tensor("embed_weight", ["V", h])],
                outputs=[_tensor("text_embeds", ["M", h])],
            )
        )
        .add_node(
            SimNode(
                node_id="multimodal_concat",
                op_type=OpType.ELEMENTWISE,
                name="multimodal_concat",
                inputs=[
                    _tensor("vision_embeds_normed", ["M_vis", h]),
                    _tensor("text_embeds", ["M", h]),
                ],
                outputs=[_tensor("fused_embeds", ["M_vis+M", h])],
                attributes={"elementwise_kind": "concat", "concat_dim": 0},
            )
        )
        # ---- Repeated LLM decoder block ----
        .add_node(
            SimNode(
                node_id="dec_input_norm",
                op_type=OpType.NORM,
                layer_group_id="decoder_layer",
                name="rms_norm",
                inputs=[_tensor("fused_embeds", ["M_vis+M", h])],
                weights=[_tensor("norm_weight", [h])],
                outputs=[_tensor("dec_normed", ["M_vis+M", h])],
                attributes={"norm_kind": "rmsnorm"},
            )
        )
        .add_node(
            SimNode(
                node_id="dec_qkv_proj",
                op_type=OpType.GEMM,
                layer_group_id="decoder_layer",
                name="qkv_gemm",
                inputs=[_tensor("dec_normed", ["M_vis+M", h])],
                weights=[_tensor("w_qkv", [h, qkv], "fp8")],
                outputs=[_tensor("dec_qkv", ["M_vis+M", qkv])],
                compute_dtype="fp8",
            )
        )
        .add_node(
            SimNode(
                node_id="dec_gqa_attn",
                op_type=OpType.ATTENTION,
                layer_group_id="decoder_layer",
                name="gqa_attention",
                inputs=[
                    _tensor("dec_qkv", ["M_vis+M", qkv]),
                    _tensor("dec_kv_cache", ["B", "S_ctx", "KV_DIM"]),
                ],
                outputs=[_tensor("dec_attn_out", ["M_vis+M", h])],
                attributes={
                    "attention_kind": "gqa",
                    "num_q_heads": 16,
                    "num_kv_heads": 4,
                    "head_dim": 128,
                    "causal": True,
                },
            )
        )
        .add_node(
            SimNode(
                node_id="dec_o_proj",
                op_type=OpType.GEMM,
                layer_group_id="decoder_layer",
                name="o_proj_gemm",
                inputs=[_tensor("dec_attn_out", ["M_vis+M", h])],
                weights=[_tensor("w_o", [h, h], "fp8")],
                outputs=[_tensor("dec_attn_proj", ["M_vis+M", h])],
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
                    _tensor("fused_embeds", ["M_vis+M", h]),
                    _tensor("dec_attn_proj", ["M_vis+M", h]),
                ],
                outputs=[_tensor("dec_hidden_1", ["M_vis+M", h])],
                attributes={"elementwise_kind": "add"},
            )
        )
        .add_node(
            SimNode(
                node_id="dec_mlp_norm",
                op_type=OpType.NORM,
                layer_group_id="decoder_layer",
                name="rms_norm_mlp",
                inputs=[_tensor("dec_hidden_1", ["M_vis+M", h])],
                weights=[_tensor("norm_weight", [h])],
                outputs=[_tensor("dec_normed_mlp", ["M_vis+M", h])],
                attributes={"norm_kind": "rmsnorm"},
            )
        )
        .add_node(
            SimNode(
                node_id="dec_gate_up",
                op_type=OpType.GEMM,
                layer_group_id="decoder_layer",
                name="swiglu_gate_up",
                inputs=[_tensor("dec_normed_mlp", ["M_vis+M", h])],
                weights=[_tensor("w_gate_up", [h, 2 * 5632], "fp8")],
                outputs=[_tensor("dec_gate_up", ["M_vis+M", 2 * 5632])],
                compute_dtype="fp8",
            )
        )
        .add_node(
            SimNode(
                node_id="dec_silu",
                op_type=OpType.ACTIVATION,
                layer_group_id="decoder_layer",
                name="silu",
                inputs=[_tensor("dec_gate_up", ["M_vis+M", 2 * 5632])],
                outputs=[_tensor("dec_act", ["M_vis+M", 5632])],
                attributes={"activation_kind": "silu"},
            )
        )
        .add_node(
            SimNode(
                node_id="dec_down",
                op_type=OpType.GEMM,
                layer_group_id="decoder_layer",
                name="swiglu_down",
                inputs=[_tensor("dec_act", ["M_vis+M", 5632])],
                weights=[_tensor("w_down", [5632, h], "fp8")],
                outputs=[_tensor("dec_mlp_out", ["M_vis+M", h])],
                compute_dtype="fp8",
            )
        )
        .add_node(
            SimNode(
                node_id="dec_residual_2",
                op_type=OpType.ELEMENTWISE,
                layer_group_id="decoder_layer",
                name="residual_add_mlp",
                inputs=[
                    _tensor("dec_hidden_1", ["M_vis+M", h]),
                    _tensor("dec_mlp_out", ["M_vis+M", h]),
                ],
                outputs=[_tensor("dec_block_out", ["M_vis+M", h])],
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
                inputs=[_tensor("dec_block_out", ["M_vis+M", h])],
                weights=[_tensor("norm_weight", [h])],
                outputs=[_tensor("final_hidden", ["M_vis+M", h])],
                attributes={"norm_kind": "rmsnorm"},
            )
        )
        .add_node(
            SimNode(
                node_id="lm_head",
                op_type=OpType.LM_HEAD,
                layer_group_id="lm_head_group",
                name="lm_head",
                inputs=[_tensor("final_hidden", ["M_vis+M", h])],
                weights=[_tensor("w_lm_head", [h, "V"], "fp8")],
                outputs=[_tensor("logits", ["M_vis+M", "V"])],
                compute_dtype="fp8",
            )
        )
        # ---- Edges ----
        .connect("vit_patch_embed", "vit_norm_1", tensor_name="vision_tokens")
        .connect("vit_norm_1", "vit_qkv", tensor_name="vit_normed")
        .connect("vit_qkv", "vit_attn", tensor_name="vit_qkv")
        .connect("vit_attn", "vit_o_proj", tensor_name="vit_attn_out")
        .connect("vit_o_proj", "vit_residual_1", tensor_name="vit_attn_proj")
        .connect("vit_residual_1", "vit_norm_2", tensor_name="vit_hidden_1")
        .connect("vit_norm_2", "vit_fc1", tensor_name="vit_normed_mlp")
        .connect("vit_fc1", "vit_gelu", tensor_name="vit_fc1_out")
        .connect("vit_gelu", "vit_fc2", tensor_name="vit_act")
        .connect("vit_fc2", "vit_residual_2", tensor_name="vit_mlp_out")
        .connect("vit_residual_2", "aligner_proj", tensor_name="vit_block_out")
        .connect("aligner_proj", "aligner_norm", tensor_name="vision_embeds")
        .connect("text_embed", "multimodal_concat", tensor_name="text_embeds")
        .connect("aligner_norm", "multimodal_concat", tensor_name="vision_embeds_normed")
        .connect("multimodal_concat", "dec_input_norm", tensor_name="fused_embeds")
        .connect("dec_input_norm", "dec_qkv_proj", tensor_name="dec_normed")
        .connect("dec_qkv_proj", "dec_gqa_attn", tensor_name="dec_qkv")
        .connect("dec_gqa_attn", "dec_o_proj", tensor_name="dec_attn_out")
        .connect("dec_o_proj", "dec_residual_1", tensor_name="dec_attn_proj")
        .connect("dec_residual_1", "dec_mlp_norm", tensor_name="dec_hidden_1")
        .connect("dec_mlp_norm", "dec_gate_up", tensor_name="dec_normed_mlp")
        .connect("dec_gate_up", "dec_silu", tensor_name="dec_gate_up")
        .connect("dec_silu", "dec_down", tensor_name="dec_act")
        .connect("dec_down", "dec_residual_2", tensor_name="dec_mlp_out")
        .connect("dec_residual_2", "final_norm", tensor_name="dec_block_out")
        .connect("final_norm", "lm_head", tensor_name="final_hidden")
        .build()
    )

    graph.symbolic_dims = {
        "M": "M",
        "M_vis": "M_vis",
        "M_vis+M": "M_vis+M",
        "B": "B",
        "S_ctx": "S_ctx",
        "H": 2048,
        "VIS_H": 1024,
        "QKV_DIM": 3072,
        "KV_DIM": 1024,  # 2 (K, V) * num_kv_heads (4) * head_dim (128)
        "V": 32000,
        "IMG": 336,
        "PATCH_DIM": 588,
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

    class _LayerNorm(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(dim)

        def forward(self, x):
            return self.norm(x)

    class _MultiHeadAttention(nn.Module):
        def __init__(self, hidden_size: int, n_heads: int, n_kv_heads: int,
                     causal: bool) -> None:
            super().__init__()
            self.n_heads = n_heads
            self.n_kv_heads = n_kv_heads
            self.head_dim = hidden_size // n_heads
            self.causal = causal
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
            if self.causal:
                causal = torch.triu(
                    torch.ones(s, s, dtype=torch.bool, device=x.device), diagonal=1
                )
                scores = scores.masked_fill(causal, float("-inf"))
            out = torch.matmul(torch.softmax(scores, dim=-1), v)
            out = out.transpose(1, 2).contiguous().view(b, s, self.n_heads * self.head_dim)
            return self.o_proj(out)

    class _ViTBlock(nn.Module):
        def __init__(self, cfg) -> None:
            super().__init__()
            vis = cfg["vision_hidden_size"]
            self.norm1 = _LayerNorm(vis)
            self.attn = _MultiHeadAttention(
                vis, cfg["vision_heads"], cfg["vision_heads"], causal=False
            )
            self.norm2 = _LayerNorm(vis)
            self.fc1 = nn.Linear(vis, 4 * vis, bias=False)
            self.fc2 = nn.Linear(4 * vis, vis, bias=False)

        def forward(self, x):
            x = x + self.attn(self.norm1(x))
            h = self.norm2(x)
            h = torch.nn.functional.gelu(self.fc1(h))
            return x + self.fc2(h)

    class _GQADecoderLayer(nn.Module):
        def __init__(self, cfg) -> None:
            super().__init__()
            hidden = cfg["text_hidden_size"]
            self.input_norm = _RMSNorm(hidden)
            self.attn = _MultiHeadAttention(
                hidden, cfg["n_heads"], cfg["n_kv_heads"], causal=True
            )
            self.mlp_norm = _RMSNorm(hidden)
            self.gate_up = nn.Linear(hidden, 2 * cfg["intermediate_size"], bias=False)
            self.down = nn.Linear(cfg["intermediate_size"], hidden, bias=False)

        def forward(self, x):
            x = x + self.attn(self.input_norm(x))
            gate, up = self.gate_up(self.mlp_norm(x)).chunk(2, dim=-1)
            return x + self.down(torch.nn.functional.silu(gate) * up)

    class MiniVLM(nn.Module):
        """Tiny ViT + Aligner + GQA LLM model mirrored by :func:`build_simgraph`."""

        def __init__(self, config=None) -> None:
            super().__init__()
            cfg = dict(DEFAULT_CONFIG)
            if config:
                cfg.update(config)
            self.config = cfg
            vis = cfg["vision_hidden_size"]
            hidden = cfg["text_hidden_size"]
            self.patch_embed = nn.Conv2d(
                3, vis, kernel_size=cfg["patch_size"], stride=cfg["patch_size"]
            )
            self.vision_layers = nn.ModuleList(
                [_ViTBlock(cfg) for _ in range(cfg["n_vision_layers"])]
            )
            self.aligner = nn.Linear(vis, hidden, bias=False)
            self.aligner_norm = _RMSNorm(hidden)
            self.text_embed = nn.Embedding(cfg["vocab_size"], hidden)
            self.decoder_layers = nn.ModuleList(
                [_GQADecoderLayer(cfg) for _ in range(cfg["n_decoder_layers"])]
            )
            self.final_norm = _RMSNorm(hidden)
            self.lm_head = nn.Linear(hidden, cfg["vocab_size"], bias=False)

        def forward(self, pixel_values, input_ids):
            v = self.patch_embed(pixel_values)
            v = v.flatten(2).transpose(1, 2)  # [B, num_patches, vis]
            for layer in self.vision_layers:
                v = layer(v)
            v = self.aligner_norm(self.aligner(v))
            t = self.text_embed(input_ids)
            x = torch.cat([v, t], dim=1)
            for layer in self.decoder_layers:
                x = layer(x)
            return self.lm_head(self.final_norm(x))


def build_torch_module():
    if not HAS_TORCH:
        return None
    torch.manual_seed(0)
    model = MiniVLM()
    model.eval()
    return model


def build_dummy_inputs():
    if not HAS_TORCH:
        return None
    cfg = DEFAULT_CONFIG
    return {
        "pixel_values": torch.randn(
            cfg["batch_size"], 3, cfg["image_size"], cfg["image_size"]
        ),
        "input_ids": torch.randint(
            0, cfg["vocab_size"], (cfg["batch_size"], cfg["seq_len"])
        ),
    }
