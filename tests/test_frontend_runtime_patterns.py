"""Torch-gated tests for capture robustness added for real runtime models (Issue #34).

Tiny CPU / meta modules reproducing, without SGLang, each pattern found in the
production captures: module-scope collapsing (``module::`` rules) with a fused
residual-add norm, rotary tables shared across layers, in-place ``out=``
writes, autocast / grad-mode wrappers, re-laid-out weights and the
``roofsim_capture::attention`` / ``moe_router`` / ``moe_experts`` stubs.
"""

from __future__ import annotations

import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from roofsim.frontends.op_registry import OpMappingRule, default_registry  # noqa: E402
from roofsim.ir.simgraph import OpType  # noqa: E402

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:  # pragma: no cover - CI without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False

H, VOCAB = 32, 64


if HAS_TORCH:

    class FusedAddNorm(nn.Module):
        """RMSNorm with an optional residual input, like runtime fused add+norm kernels."""

        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(H))

        def forward(self, x, residual=None):
            x = x.float()
            if residual is not None:
                x = x + residual.float()
                residual = x.to(torch.bfloat16)
            y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
            y = (y * self.weight.float()).to(torch.bfloat16)
            return y if residual is None else (y, residual)

    class SharedRope(nn.Module):
        """Rotary table registered as a non-persistent buffer, shared by all layers."""

        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("cache", torch.ones(128, H), persistent=False)

        def forward(self, pos, x):
            return x * self.cache.index_select(0, pos).to(x.dtype)

    class Block(nn.Module):
        def __init__(self, rope: SharedRope) -> None:
            super().__init__()
            self.norm = FusedAddNorm()
            self.proj = nn.Linear(H, H, bias=False)
            self.rope = rope
            self.out = nn.Linear(H, H, bias=False)

        def forward(self, pos, x, residual):
            if residual is None:
                h, residual = self.norm(x), x
            else:
                h, residual = self.norm(x, residual)
            q = self.rope(pos, self.proj(h))
            buf = torch.empty_like(q)
            torch.mul(q, 2.0, out=buf)  # in-place out=: later code keeps reading `buf`
            return self.out(buf), residual

    class TinyRuntimeLM(nn.Module):
        def __init__(self, layers: int = 3) -> None:
            super().__init__()
            self.embed = nn.Embedding(VOCAB, H)
            rope = SharedRope()
            self.layers = nn.ModuleList([Block(rope) for _ in range(layers)])
            self.final = FusedAddNorm()
            self.head = nn.Linear(H, VOCAB, bias=False)

        def forward(self, ids, pos):
            x, residual = self.embed(ids), None
            for layer in self.layers:
                x, residual = layer(pos, x, residual)
            y, _ = self.final(x, residual)
            with torch.autocast("cpu", enabled=False):
                return self.head(y.float()).float()


def _registry():
    reg = default_registry()
    reg.register(OpMappingRule(f"module::{__name__}.FusedAddNorm", OpType.NORM, prologue_op=OpType.ELEMENTWISE,
                               default_attributes={"norm_kind": "rmsnorm"}))
    reg.register(OpMappingRule(f"module::{__name__}.SharedRope", OpType.ELEMENTWISE,
                               default_attributes={"elementwise_kind": "rope"}))
    return reg


@unittest.skipUnless(HAS_TORCH, "torch not installed (pip install roofsim[fx])")
class RuntimePatternCaptureTest(unittest.TestCase):
    LAYERS = 3

    def setUp(self) -> None:
        torch.manual_seed(0)
        with torch.device("meta"):
            self.model = TinyRuntimeLM(self.LAYERS).to(torch.bfloat16)
        self.model.head.float()
        self.model.requires_grad_(False)  # inference: out= ops reject autograd
        self.args = (torch.zeros(6, dtype=torch.int64, device="meta"), torch.zeros(6, dtype=torch.int64, device="meta"))

    def _capture(self, **kw):
        from roofsim.frontends.fx_capture import capture_fx

        kw.setdefault("registry", _registry())
        return capture_fx(self.model, self.args, dynamic_shapes={"ids": {0: "T"}, "pos": {0: "T"}},
                          trace_mode="export", **kw)

    def test_module_scopes_collapse_and_fold(self) -> None:
        res = self._capture()
        g, rep = res.graph, res.report
        self.assertEqual(g.validate(), [])
        self.assertEqual(rep.unmapped_ops, {})
        mods = rep.module_scopes
        self.assertEqual(mods[f"module::{__name__}.FusedAddNorm"], self.LAYERS + 1)
        self.assertEqual(mods[f"module::{__name__}.SharedRope"], self.LAYERS)
        groups = g.layer_groups
        self.assertEqual(len(groups), 1)
        # the residual add is peeled into its own node, so every layer is identical
        self.assertEqual(groups[0].repeat, self.LAYERS)
        flat = self._capture(fold_layers=False).graph
        ops = Counter(n.op_type.value for n in flat.nodes)
        self.assertEqual(ops["norm"], self.LAYERS + 1)
        self.assertEqual(ops["gemm"], 2 * self.LAYERS + 1)
        # residual add peeled off every norm that receives a residual
        prologues = [n for n in flat.nodes if n.attributes.get("module_part") == "prologue"]
        self.assertEqual(len(prologues), self.LAYERS)
        self.assertTrue(all(n.op_type is OpType.ELEMENTWISE and len(n.inputs) == 2 for n in prologues))
        # norms keep a single activation input
        norms = [n for n in flat.nodes if n.op_type is OpType.NORM]
        self.assertTrue(all(len(n.inputs) == 1 for n in norms))

    def test_shared_rope_table_is_a_constant(self) -> None:
        rep = self._capture().report
        self.assertEqual(len(rep.constants), 1)
        self.assertTrue(rep.constants[0].endswith("rope.cache"))
        g = self._capture(fold_layers=False).graph
        names = {w.name for n in g.nodes for w in n.weights} | {t.name for n in g.nodes for t in n.inputs}
        self.assertNotIn(rep.constants[0], names)
        params = sum(p.numel() * p.element_size() for p in self.model.parameters())
        self.assertEqual(sum(w.nbytes() for n in g.nodes for w in n.weights), params)

    def test_out_variant_keeps_data_dependency(self) -> None:
        g = self._capture(fold_layers=False).graph
        by = {n.node_id: n for n in g.nodes}
        preds: dict[str, set[str]] = {}
        for e in g.edges:
            preds.setdefault(e.dst, set()).add(e.src)
        out_proj = [n for n in g.nodes if n.op_type is OpType.GEMM and n.weights
                    and n.weights[0].name.endswith("out.weight")]
        self.assertEqual(len(out_proj), self.LAYERS)
        for n in out_proj:
            self.assertTrue(any(by[p].attributes.get("source_op", "").startswith("aten::mul")
                                for p in preds.get(n.node_id, ())), n.node_id)

    def test_autocast_wrapper_inlined(self) -> None:
        rep = self._capture().report
        self.assertNotIn("aten::wrap_with_autocast", rep.unmapped_ops)
        self.assertGreaterEqual(sum(rep.inlined_wrappers.values()), 1)

    def test_collapse_can_be_disabled(self) -> None:
        rep = self._capture(collapse_modules=False).report
        self.assertEqual(rep.module_scopes, {})
        self.assertEqual(rep.op_counts.get("norm", 0), 0)

    def test_cycle_creating_scope_falls_back(self) -> None:
        class Weird(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.norm = FusedAddNorm()
                self.lin = nn.Linear(H, H)

            def forward(self, x):
                return self.norm(x)

        m = Weird()
        from roofsim.frontends.fx_capture import capture_fx

        res = capture_fx(m, (torch.zeros(4, H),), registry=_registry(), trace_mode="export", fold_layers=False)
        self.assertEqual(res.graph.validate(), [])


@unittest.skipUnless(HAS_TORCH, "torch not installed (pip install roofsim[fx])")
class DerivedWeightTest(unittest.TestCase):
    def test_relaid_weight_is_counted_once(self) -> None:
        class Absorbed(nn.Module):
            """Like MLA's w_kc: a load-time copy replaces the original parameter in forward."""

            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(H, 2 * H, bias=False)
                self.w_kc = self.proj.weight.detach().clone().view(2, H, H)

            def forward(self, x):
                return torch.bmm(x.unsqueeze(0).expand(2, -1, -1), self.w_kc).sum(0)

        from roofsim.frontends.fx_capture import capture_fx

        m = Absorbed()
        res = capture_fx(m, (torch.zeros(4, H),), trace_mode="export", fold_layers=False)
        rep = res.report
        weights = sum(w.nbytes() for n in res.graph.nodes for w in n.weights)
        params = sum(p.numel() * p.element_size() for p in m.parameters())
        self.assertEqual(list(rep.unread_weights), ["proj.weight"])
        self.assertEqual(len(rep.derived_weights), 1)
        self.assertEqual(weights, params - sum(rep.unread_weights.values()) + sum(rep.derived_weights.values()))


@unittest.skipUnless(HAS_TORCH, "torch not installed (pip install roofsim[fx])")
class CaptureAttentionStubTest(unittest.TestCase):
    def test_stub_maps_to_attention_with_kv_cache(self) -> None:
        from roofsim.cost.roofline import kv_cache_inputs
        from roofsim.frontends import capture_ops
        from roofsim.frontends.fx_capture import capture_fx

        class Attn(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.qkv = nn.Linear(H, H + 16)

            def forward(self, x, ctx):
                q, k, v = self.qkv(x).split([H, 8, 8], -1)
                kc = ctx.new_empty(ctx.shape[0], ctx.shape[1], 8, dtype=q.dtype)
                vc = ctx.new_empty(ctx.shape[0], ctx.shape[1], 8, dtype=q.dtype)
                return capture_ops.attention(q, k, v, kc, vc, num_q_heads=4, num_kv_heads=1, head_dim=8,
                                             v_head_dim=8, attention_kind="mqa")

        res = capture_fx(Attn(), (torch.zeros(6, H), torch.zeros(2, 9, dtype=torch.int64)),
                         dynamic_shapes={"x": {0: "M"}, "ctx": {0: "B", 1: "S_ctx"}}, trace_mode="export",
                         fold_layers=False)
        attn = [n for n in res.graph.nodes if n.op_type is OpType.ATTENTION]
        self.assertEqual(len(attn), 1)
        a = attn[0]
        self.assertEqual(a.attributes["attention_kind"], "mqa")
        self.assertEqual((a.attributes["num_q_heads"], a.attributes["num_kv_heads"]), (4, 1))
        self.assertEqual([c.shape for c in kv_cache_inputs(a)], [["B", "S_ctx", 8], ["B", "S_ctx", 8]])
        self.assertEqual(res.report.unmapped_ops, {})

    def test_stub_refuses_to_execute(self) -> None:
        from roofsim.frontends import capture_ops

        with self.assertRaises(RuntimeError):
            capture_ops.attention(torch.zeros(2, 4), None, None, torch.zeros(1, 3, 4), None, num_q_heads=1,
                                  num_kv_heads=1, head_dim=4, v_head_dim=4, attention_kind="mha")
        with self.assertRaises(ValueError):
            capture_ops.attention(torch.zeros(2, 4), None, None, torch.zeros(1, 3, 4), None, num_q_heads=1,
                                  num_kv_heads=1, head_dim=4, v_head_dim=4, attention_kind="bogus")

    def test_classify_attention(self) -> None:
        from roofsim.frontends.capture_ops import classify_attention

        self.assertEqual(classify_attention(8, 8, 64, 64), "mha")
        self.assertEqual(classify_attention(8, 2, 64, 64), "gqa")
        self.assertEqual(classify_attention(8, 1, 64, 64), "mqa")
        self.assertEqual(classify_attention(16, 1, 576, 512), "mla")


@unittest.skipUnless(HAS_TORCH, "torch not installed (pip install roofsim[fx])")
class CaptureMoeStubTest(unittest.TestCase):
    """``roofsim_capture::moe_router`` / ``moe_experts`` (Issue #58)."""

    def _moe(self):
        from roofsim.frontends import capture_ops

        class Moe(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.gate = nn.Linear(H, 8, bias=False)
                self.bias = nn.Parameter(torch.zeros(8))
                self.w13 = nn.Parameter(torch.zeros(8, 2 * 16, H))
                self.w2 = nn.Parameter(torch.zeros(8, H, 16))

            def forward(self, x):
                weights, ids = capture_ops.moe_router(self.gate(x), top_k=2, correction_bias=self.bias)
                return capture_ops.moe_experts(x, weights, ids, self.w13, self.w2)

        return Moe()

    def test_router_and_experts_nodes(self) -> None:
        from roofsim.frontends.fx_capture import capture_fx

        with torch.device("meta"):
            model = self._moe()
        res = capture_fx(model, (torch.zeros(6, H, device="meta"),), dynamic_shapes={"x": {0: "T"}},
                         trace_mode="export", fold_layers=False)
        self.assertEqual(res.report.unmapped_ops, {})
        router = next(n for n in res.graph.nodes if n.op_type is OpType.MOE_ROUTER)
        experts = next(n for n in res.graph.nodes if n.op_type is OpType.MOE_FUSED)
        self.assertEqual((router.attributes["top_k"], router.attributes["n_routed_experts"]), (2, 8))
        self.assertEqual((experts.attributes["top_k"], experts.attributes["n_experts"]), (2, 8))
        self.assertEqual(experts.attributes["flops"], f"{2 * 2 * (32 * H + H * 16)}*(T)")
        self.assertIn((router.node_id, experts.node_id), {(e.src, e.dst) for e in res.graph.edges})
        # Every parameter is a weight of some node (correction bias on the router).
        weights = sum(w.nbytes() for n in res.graph.nodes for w in n.weights)
        self.assertEqual(weights, sum(p.numel() * p.element_size() for p in model.parameters()))
        self.assertEqual(len(router.weights), 1)

    def test_stubs_refuse_to_execute_and_validate(self) -> None:
        from roofsim.frontends import capture_ops

        with self.assertRaises(RuntimeError):
            capture_ops.moe_router(torch.zeros(3, 8), top_k=2)
        with self.assertRaises(RuntimeError):
            capture_ops.moe_experts(torch.zeros(3, 4), torch.zeros(3, 2), torch.zeros(3, 2, dtype=torch.int32),
                                    torch.zeros(8, 6, 4), torch.zeros(8, 4, 3))
        with self.assertRaises(ValueError):
            capture_ops.moe_router(torch.zeros(3, 8), top_k=0)
        with self.assertRaises(ValueError):
            capture_ops.moe_experts(torch.zeros(3, 4), None, None, torch.zeros(6, 4), torch.zeros(4, 3))

    def test_register_moe_is_idempotent(self) -> None:
        from roofsim.frontends import capture_ops

        self.assertEqual(capture_ops.register_moe(), capture_ops.register_moe())


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(HAS_TORCH, "torch not installed (pip install roofsim[fx])")
class SdpaAttributesTest(unittest.TestCase):
    def test_sdpa_records_kv_len_and_no_persistent_cache(self) -> None:
        from roofsim.cost.roofline import compute_flops, kv_cache_inputs
        from roofsim.frontends.fx_capture import capture_fx

        class Sdpa(nn.Module):
            def forward(self, q, k, v):
                return torch.nn.functional.scaled_dot_product_attention(q, k, v)

        q, k, v = torch.zeros(1, 4, 6, 8), torch.zeros(1, 4, 10, 8), torch.zeros(1, 4, 10, 8)
        res = capture_fx(Sdpa(), (q, k, v), trace_mode="export", fold_layers=False)
        attn = next(n for n in res.graph.nodes if n.op_type is OpType.ATTENTION)
        self.assertEqual(attn.attributes["kv_len"], 10)
        self.assertEqual(kv_cache_inputs(attn), [])
        # 4 * q_rows(1*4*6) * kv_len(10) * d(4 heads * 8)
        self.assertEqual(compute_flops(attn), 4 * 24 * 10 * 32)

    def test_sdpa_with_k_aliasing_v(self) -> None:
        from roofsim.frontends.fx_capture import capture_fx

        class Sdpa(nn.Module):
            def forward(self, q, kv):
                return torch.nn.functional.scaled_dot_product_attention(q, kv, kv, enable_gqa=True)

        res = capture_fx(Sdpa(), (torch.zeros(1, 4, 6, 8), torch.zeros(1, 2, 10, 8)), trace_mode="export",
                         fold_layers=False)
        attn = next(n for n in res.graph.nodes if n.op_type is OpType.ATTENTION)
        self.assertEqual(len(attn.inputs), 2)  # k is v: one input tensor
        self.assertEqual((attn.attributes["num_q_heads"], attn.attributes["num_kv_heads"]), (4, 2))
        self.assertEqual(attn.attributes["attention_kind"], "gqa")
        self.assertEqual(attn.attributes["kv_len"], 10)
