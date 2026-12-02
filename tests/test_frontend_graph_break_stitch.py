"""Torch-gated CPU tests for the online hook's graph-break stitching (M4-01c, Issue #61).

A tiny decoder whose attention kernel calls a function Dynamo cannot trace
(``torch._dynamo.disable``) reproduces what a live runtime produces: the
forward is split into fragments at every attention call.  The tests compile
it with the RoofSim backend for several batch sizes, then stitch the capture
offline and check the model graph.  Plus the generic ``fx_capture`` fixes the
live capture needed: in-place kernels returning nothing (``fused_qknorm(q, k)``,
``buf.copy_(logits)``), and buffers as constants.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from roofsim.ir.simgraph import OpType, SimGraph  # noqa: E402

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - CI without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False

VOCAB, HIDDEN, QH, KVH, HD, FFN, LAYERS = 64, 32, 4, 2, 8, 48, 3

if HAS_TORCH:

    @torch._dynamo.disable
    def _opaque_attention(q, k_cache, v_cache, n_rep):
        """Stands in for a paged-attention kernel: untraceable, reads q + the caches."""
        k = k_cache.repeat_interleave(n_rep, dim=1)
        v = v_cache.repeat_interleave(n_rep, dim=1)
        o = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
        return o.transpose(0, 1).contiguous()

    class _Attn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.qkv = nn.Linear(HIDDEN, (QH + 2 * KVH) * HD, bias=False)
            self.o_proj = nn.Linear(QH * HD, HIDDEN, bias=False)

        def forward(self, x, k_cache, v_cache):
            t = x.shape[0]
            q, k, v = self.qkv(x).split([QH * HD, KVH * HD, KVH * HD], dim=-1)
            q, k, v = q.view(t, QH, HD), k.view(t, KVH, HD), v.view(t, KVH, HD)
            k_cache[:t].copy_(k)  # in-place cache write (runtime state)
            v_cache[:t].copy_(v)
            o = _opaque_attention(q, k_cache[:t], v_cache[:t], QH // KVH)
            return self.o_proj(o.reshape(t, QH * HD))

    class _Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n1 = nn.RMSNorm(HIDDEN)
            self.attn = _Attn()
            self.n2 = nn.RMSNorm(HIDDEN)
            self.up = nn.Linear(HIDDEN, FFN, bias=False)
            self.down = nn.Linear(FFN, HIDDEN, bias=False)

        def forward(self, x, k_cache, v_cache):
            x = x + self.attn(self.n1(x), k_cache, v_cache)
            return x + self.down(F.silu(self.up(self.n2(x))))

    class _Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(VOCAB, HIDDEN)
            self.layers = nn.ModuleList([_Layer() for _ in range(LAYERS)])
            self.norm = nn.RMSNorm(HIDDEN)
            self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)
            self.lm_head.weight = self.embed.weight  # tied
            self.k_caches = [torch.zeros(16, KVH, HD) for _ in range(LAYERS)]
            self.v_caches = [torch.zeros(16, KVH, HD) for _ in range(LAYERS)]

        def forward(self, ids):
            # Unrolled on purpose: Dynamo skips a whole frame that graph-breaks inside a
            # ``for`` loop, whereas runtimes compile the model's top frame.
            x = self.embed(ids)
            x = self.layers[0](x, self.k_caches[0], self.v_caches[0])
            x = self.layers[1](x, self.k_caches[1], self.v_caches[1])
            x = self.layers[2](x, self.k_caches[2], self.v_caches[2])
            return self.lm_head(self.norm(x))


@unittest.skipUnless(HAS_TORCH, "torch not installed (pip install roofsim[fx])")
class GraphBreakStitchTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        torch._dynamo.reset()

    def tearDown(self) -> None:
        torch._dynamo.reset()

    def _capture(self, tmp: str, sizes=(1, 2, 4)) -> tuple[nn.Module, dict]:
        from roofsim.frontends.runtime_hook import make_roofsim_compile_backend, stitch_capture

        model = _Model().eval()
        for t in sizes:
            torch._dynamo.reset()  # one static compile per size, as runtimes do per batch size
            backend = make_roofsim_compile_backend(tmp)
            compiled = torch.compile(model, backend=backend, dynamic=False)
            ids = torch.randint(0, VOCAB, (t,))
            with torch.no_grad():
                torch.testing.assert_close(compiled(ids), model(ids))
        return model, stitch_capture(tmp, model_name="tiny")

    def test_fragments_are_stitched_into_a_model_graph(self) -> None:
        from roofsim.frontends.runtime_hook import (
            MODEL_GRAPH_NAME,
            MODEL_UNFOLDED_NAME,
            load_manifest,
        )

        with tempfile.TemporaryDirectory() as tmp:
            model, report = self._capture(tmp)
            manifest = load_manifest(tmp)
            self.assertTrue(all(e["status"] == "ok" for e in manifest["subgraphs"]))
            # Before: the forward was split at every attention call.
            self.assertGreater(manifest["num_subgraphs"], LAYERS)
            self.assertEqual(report["errors"], [])
            self.assertEqual(report["compiled_token_counts"], [1, 2, 4])
            for fwd in report["forwards"]:
                self.assertEqual(fwd["boundaries"], {"attention": LAYERS})
                self.assertEqual(fwd["unrecovered_boundaries"], [])
            graph = SimGraph.load(Path(tmp) / MODEL_GRAPH_NAME)
            flat = SimGraph.load(Path(tmp) / MODEL_UNFOLDED_NAME)
        self.assertEqual(graph.validate(), [])
        self.assertEqual(graph.source_frontend, "generic_runtime_hook")  # no framework= -> "generic"
        self.assertEqual([g.repeat for g in graph.layer_groups], [LAYERS])
        self.assertEqual(sorted(graph.symbolic_dims), ["B", "S_ctx", "S_new"])
        attn = [n for n in graph.nodes if n.op_type is OpType.ATTENTION]
        self.assertEqual(len(attn), 1)
        a = attn[0].attributes
        self.assertEqual((a["num_q_heads"], a["num_kv_heads"], a["head_dim"], a["attention_kind"]),
                         (QH, KVH, HD, "gqa"))
        self.assertEqual(attn[0].inputs[0].shape, ["B*S_new", QH * HD])
        self.assertIn(["B", "S_ctx", KVH * HD], [t.shape for t in attn[0].inputs])
        ops = Counter(n.op_type for n in flat.nodes)
        self.assertEqual(ops[OpType.ATTENTION], LAYERS)
        self.assertEqual(ops[OpType.GEMM], 4 * LAYERS + 1)  # qkv, o, up, down per layer + tied lm_head matmul
        self.assertEqual(ops[OpType.EMBEDDING], 1)
        self.assertEqual(Counter(n.op_type for n in graph.expand_layer_groups().nodes), ops)
        # Weight bytes == parameter bytes (tied embedding counted once).
        params = sum(p.numel() * p.element_size() for p in model.parameters())
        self.assertEqual(sum(w.nbytes() * graph.effective_repeat(n) for n in graph.nodes for w in n.weights), params)

    def test_single_size_is_reported_not_silent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _model, report = self._capture(tmp, sizes=(2,))
        self.assertTrue(any("only one compiled size" in w for w in report["warnings"]))

    def test_trace_calls_off_keeps_m2_behaviour(self) -> None:
        from roofsim.frontends.runtime_hook import CALLS_NAME, make_roofsim_compile_backend

        model = _Model().eval()
        with tempfile.TemporaryDirectory() as tmp:
            compiled = torch.compile(model, backend=make_roofsim_compile_backend(tmp, trace_calls=False))
            with torch.no_grad():
                compiled(torch.randint(0, VOCAB, (2,)))
            self.assertFalse((Path(tmp) / CALLS_NAME).exists())
            self.assertEqual(list(Path(tmp).glob("*.fragment.json")), [])
            self.assertTrue(list(Path(tmp).glob("*.simgraph.json")))

    def test_max_traced_calls_caps_the_log(self) -> None:
        from roofsim.frontends.runtime_hook import CALLS_NAME, make_roofsim_compile_backend

        model = _Model().eval()
        with tempfile.TemporaryDirectory() as tmp:
            compiled = torch.compile(model, backend=make_roofsim_compile_backend(tmp, max_traced_calls=5))
            with torch.no_grad():
                for _ in range(3):
                    compiled(torch.randint(0, VOCAB, (2,)))
            lines = (Path(tmp) / CALLS_NAME).read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 5)


@unittest.skipUnless(HAS_TORCH, "torch not installed (pip install roofsim[fx])")
class InPlaceWriteCaptureTest(unittest.TestCase):
    """Kernels that only write their arguments in place produce nodes (generic fx_capture fix)."""

    def setUp(self) -> None:
        torch._dynamo.reset()

    def tearDown(self) -> None:
        torch._dynamo.reset()

    def _graph(self, fn, *args):
        from roofsim.frontends.fx_capture import graph_module_to_simgraph
        from roofsim.frontends.runtime_hook import _weight_placeholders

        out = {}

        def backend(gm, example_inputs):
            weights, tables = _weight_placeholders(gm, list(example_inputs))
            out["result"] = graph_module_to_simgraph(gm, weight_placeholders=weights, constant_placeholders=tables)
            return gm.forward

        torch.compile(fn, backend=backend, fullgraph=True)(*args)
        return out["result"]

    def test_copy_into_buffer_is_the_output(self) -> None:
        head = nn.Linear(8, 16, bias=False)

        def fn(x, buf):
            buf.copy_(head(x))

        result = self._graph(fn, torch.randn(2, 8), torch.empty(2, 16))
        ops = [n.op_type for n in result.graph.nodes]
        self.assertEqual(ops, [OpType.GEMM, OpType.ELEMENTWISE])
        copy = result.graph.nodes[1]
        self.assertEqual(copy.outputs[0].shape, [2, 16])
        self.assertEqual([(e.src, e.dst) for e in result.graph.edges], [(result.graph.nodes[0].node_id, copy.node_id)])

    def test_inplace_custom_op_writes_are_outputs(self) -> None:
        @torch.library.custom_op("roofsim_test::inplace_qknorm", mutates_args=("q", "k"))
        def _qknorm(q: torch.Tensor, k: torch.Tensor, w: torch.Tensor) -> None:
            q.mul_(w)
            k.mul_(w)

        q_proj = nn.Linear(8, 8, bias=False)
        k_proj = nn.Linear(8, 8, bias=False)
        w = torch.ones(4)

        def fn(x):
            q, k = q_proj(x).view(2, 2, 4), k_proj(x).view(2, 2, 4)
            torch.ops.roofsim_test.inplace_qknorm(q, k, w)
            return q.reshape(2, 8) + k.reshape(2, 8)

        from roofsim.frontends.op_registry import OpMappingRule, default_registry

        reg = default_registry()
        reg.register(OpMappingRule("roofsim_test::*qknorm*", OpType.NORM, "test", match="glob"))
        from roofsim.frontends.fx_capture import graph_module_to_simgraph

        out = {}

        def backend(gm, example_inputs):
            out["r"] = graph_module_to_simgraph(gm, registry=reg)
            return gm.forward

        torch.compile(fn, backend=backend, fullgraph=True)(torch.randn(2, 8))
        g = out["r"].graph
        norm = next(n for n in g.nodes if n.op_type is OpType.NORM)
        self.assertEqual(sorted(t.shape for t in norm.outputs), [[2, 2, 4], [2, 2, 4]])
        add = next(n for n in g.nodes if n.op_type is OpType.ELEMENTWISE and n.node_id.startswith("add"))
        self.assertIn(norm.node_id, {e.src for e in g.edges if e.dst == add.node_id})

    def test_buffer_placeholders_are_constants(self) -> None:
        class Rope(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("cos_sin", torch.randn(32, 8))

            def forward(self, x, pos):
                return x * self.cos_sin.index_select(0, pos)

        result = self._graph(Rope(), torch.randn(4, 8), torch.arange(4))
        self.assertEqual(result.report.constants, ["cos_sin"])
        self.assertEqual([w.name for n in result.graph.nodes for w in n.weights], [])


if __name__ == "__main__":
    unittest.main()
