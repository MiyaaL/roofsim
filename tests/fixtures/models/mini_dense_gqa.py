"""Mini Dense GQA Transformer structural reference fixture (Milestone M2-04).

Provides two independent representations of the *same* architecture:

1. ``build_simgraph()`` -- a pure-stdlib canonical :class:`~roofsim.ir.simgraph.SimGraph`
   built through :class:`~roofsim.frontends.spec_builder.SpecGraphBuilder`.
2. ``build_torch_module()`` -- an optional tiny ``torch.nn.Module`` (guarded by
   ``try: import torch``) whose forward pass mirrors the SimGraph topology.

Topology: Embedding -> [RMSNorm -> QKV GEMM -> GQA Attention -> O-proj -> TP
AllReduce -> residual -> RMSNorm -> SwiGLU MLP -> residual] x 2 -> final norm
-> LM Head.
"""

from __future__ import annotations

from roofsim.frontends.spec_builder import SpecGraphBuilder
from roofsim.ir.simgraph import LayerGroup, OpType, SimGraph, SimNode, TensorMeta

try:  # PyTorch is an *optional* frontend dependency; core IR stays stdlib-only.
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised on pure-stdlib runners
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False


GRAPH_ID = "mini_dense_gqa"
DEFAULT_CONFIG = {
    "vocab_size": 128,
    "hidden_size": 64,
    "n_layers": 2,
    "n_heads": 4,
    "n_kv_heads": 2,
    "intermediate_size": 128,
    "batch_size": 2,
    "seq_len": 8,
}


def _tensor(name: str, shape: list[int | str], dtype: str = "bf16") -> TensorMeta:
    return TensorMeta(name=name, shape=shape, dtype=dtype)


def build_simgraph() -> SimGraph:
    """Build the canonical SimGraph for a 2-layer Dense GQA decoder."""
    h = "H"
    qkv = "QKV_DIM"

    graph = (
        SpecGraphBuilder(GRAPH_ID, model_name="Mini Dense GQA")
        .add_layer_group(
            LayerGroup(group_id="decoder_layer", repeat=2, stage="decoder",
                       display_name="Dense GQA Block")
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
        # ---- Repeated decoder block (template, repeat=2) ----
        .add_node(
            SimNode(
                node_id="dec_input_norm",
                op_type=OpType.NORM,
                layer_group_id="decoder_layer",
                name="rms_norm",
                inputs=[_tensor("hidden", ["M", h])],
                weights=[_tensor("norm_weight", [h])],
                outputs=[_tensor("normed", ["M", h])],
                attributes={"norm_kind": "rmsnorm", "eps": 1e-6},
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
                    "rope": True,
                },
                execution={"role": "both"},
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
                node_id="dec_tp_all_reduce",
                op_type=OpType.COLLECTIVE,
                layer_group_id="decoder_layer",
                name="tp_all_reduce",
                inputs=[_tensor("attn_proj", ["M", h])],
                outputs=[_tensor("attn_reduced", ["M", h])],
                attributes={"collective_kind": "all_reduce", "tp_size": 8},
            )
        )
        .add_node(
            SimNode(
                node_id="dec_residual_1",
                op_type=OpType.ELEMENTWISE,
                layer_group_id="decoder_layer",
                name="residual_add",
                inputs=[_tensor("hidden", ["M", h]), _tensor("attn_reduced", ["M", h])],
                outputs=[_tensor("hidden_1", ["M", h])],
                attributes={"elementwise_kind": "add"},
            )
        )
        .add_node(
            SimNode(
                node_id="dec_mlp_norm",
                op_type=OpType.NORM,
                layer_group_id="decoder_layer",
                name="rms_norm_mlp",
                inputs=[_tensor("hidden_1", ["M", h])],
                weights=[_tensor("norm_weight", [h])],
                outputs=[_tensor("normed_mlp", ["M", h])],
                attributes={"norm_kind": "rmsnorm", "eps": 1e-6},
            )
        )
        .add_node(
            SimNode(
                node_id="dec_gate_up_proj",
                op_type=OpType.GEMM,
                layer_group_id="decoder_layer",
                name="swiglu_gate_up",
                inputs=[_tensor("normed_mlp", ["M", h])],
                weights=[_tensor("w_gate_up", [h, 2 * 5632], "fp8")],
                outputs=[_tensor("gate_up", ["M", 2 * 5632])],
                compute_dtype="fp8",
                attributes={"fused": "gate_up"},
            )
        )
        .add_node(
            SimNode(
                node_id="dec_silu",
                op_type=OpType.ACTIVATION,
                layer_group_id="decoder_layer",
                name="silu",
                inputs=[_tensor("gate_up", ["M", 2 * 5632])],
                outputs=[_tensor("act", ["M", 5632])],
                attributes={"activation_kind": "silu", "fused": "swiglu"},
            )
        )
        .add_node(
            SimNode(
                node_id="dec_down_proj",
                op_type=OpType.GEMM,
                layer_group_id="decoder_layer",
                name="swiglu_down",
                inputs=[_tensor("act", ["M", 5632])],
                weights=[_tensor("w_down", [5632, h], "fp8")],
                outputs=[_tensor("mlp_out", ["M", h])],
                compute_dtype="fp8",
            )
        )
        .add_node(
            SimNode(
                node_id="dec_residual_2",
                op_type=OpType.ELEMENTWISE,
                layer_group_id="decoder_layer",
                name="residual_add_mlp",
                inputs=[_tensor("hidden_1", ["M", h]), _tensor("mlp_out", ["M", h])],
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
        .connect("dec_o_proj", "dec_tp_all_reduce", tensor_name="attn_proj")
        .connect("dec_tp_all_reduce", "dec_residual_1", tensor_name="attn_reduced")
        .connect("dec_residual_1", "dec_mlp_norm", tensor_name="hidden_1")
        .connect("dec_mlp_norm", "dec_gate_up_proj", tensor_name="normed_mlp")
        .connect("dec_gate_up_proj", "dec_silu", tensor_name="gate_up")
        .connect("dec_silu", "dec_down_proj", tensor_name="act")
        .connect("dec_down_proj", "dec_residual_2", tensor_name="mlp_out")
        .connect("dec_residual_2", "final_norm", tensor_name="block_out")
        .connect("final_norm", "lm_head", tensor_name="final_hidden")
        .build()
    )

    graph.symbolic_dims = {
        "M": "M",
        "S_ctx": "S_ctx",
        "B": "B",
        "H": 2048,
        "QKV_DIM": 3072,
        "KV_DIM": 1024,  # 2 (K, V) * num_kv_heads (4) * head_dim (128)
        "V": 32000,
        "num_q_heads": 16,
        "num_kv_heads": 4,
        "head_dim": 128,
        "tp_size": 8,
    }
    return graph


# --------------------------------------------------------------------------- #
# Optional tiny PyTorch counterpart (no GPU / no torch required by core tests) #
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
            attn = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn, v)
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

    class _DenseDecoderLayer(nn.Module):
        def __init__(self, cfg) -> None:
            super().__init__()
            self.input_norm = _RMSNorm(cfg["hidden_size"])
            self.attn = _GQAAttention(
                cfg["hidden_size"], cfg["n_heads"], cfg["n_kv_heads"]
            )
            self.mlp_norm = _RMSNorm(cfg["hidden_size"])
            self.mlp = _SwiGLU(cfg["hidden_size"], cfg["intermediate_size"])

        def forward(self, x):
            x = x + self.attn(self.input_norm(x))
            x = x + self.mlp(self.mlp_norm(x))
            return x

    class MiniDenseGQA(nn.Module):
        """Tiny 2-layer Dense GQA model mirrored by :func:`build_simgraph`."""

        def __init__(self, config=None) -> None:
            super().__init__()
            cfg = dict(DEFAULT_CONFIG)
            if config:
                cfg.update(config)
            self.config = cfg
            self.embed = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
            self.layers = nn.ModuleList(
                [_DenseDecoderLayer(cfg) for _ in range(cfg["n_layers"])]
            )
            self.final_norm = _RMSNorm(cfg["hidden_size"])
            self.lm_head = nn.Linear(cfg["hidden_size"], cfg["vocab_size"], bias=False)

        def forward(self, input_ids):
            x = self.embed(input_ids)
            for layer in self.layers:
                x = layer(x)
            return self.lm_head(self.final_norm(x))


def build_torch_module():
    """Return a tiny ``MiniDenseGQA`` instance, or ``None`` when torch is absent."""
    if not HAS_TORCH:
        return None
    torch.manual_seed(0)
    model = MiniDenseGQA()
    model.eval()
    return model


def build_dummy_inputs():
    """Return CPU dummy inputs for one forward pass, or ``None`` without torch."""
    if not HAS_TORCH:
        return None
    cfg = DEFAULT_CONFIG
    return {
        "input_ids": torch.randint(
            0, cfg["vocab_size"], (cfg["batch_size"], cfg["seq_len"])
        )
    }
