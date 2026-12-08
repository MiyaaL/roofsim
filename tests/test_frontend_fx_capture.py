"""Torch-gated tests for offline FX capture (M2-02) and the torch.compile hook (M2-03).

All tests run on CPU only and are skipped cleanly when PyTorch is not installed.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from roofsim.frontends.op_registry import (  # noqa: E402
    CanonicalOpRegistry,
    OpMappingRule,
    default_registry,
)
from roofsim.frontends.spec_builder import SpecGraphBuilder  # noqa: E402
from roofsim.ir.simgraph import OpType, SimGraph, SimNode, TensorMeta  # noqa: E402

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - CI without torch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

try:
    import jsonschema
except ImportError:  # pragma: no cover
    jsonschema = None  # type: ignore[assignment]

SCHEMA_PATH = ROOT / "schemas" / "simgraph.schema.json"
VOCAB, HIDDEN, HEADS, FFN = 64, 32, 4, 48
BLOCK_OPS = ["norm", "gemm", "attention", "gemm", "elementwise",
             "norm", "gemm", "activation", "gemm", "elementwise"]


def _expected_multiset(n_layers: int) -> Counter[str]:
    ops = Counter({"embedding": 1, "norm": 1, "gemm": 1})  # embed, final norm, lm head
    for _ in range(n_layers):
        ops.update(BLOCK_OPS)
    return ops


def _multiset(graph: SimGraph) -> Counter[str]:
    return Counter(n.op_type.value for n in graph.nodes)


def _weight_bytes(graph: SimGraph) -> float:
    return sum(w.nbytes() for n in graph.nodes for w in n.weights)


def _schema_errors(graph: SimGraph) -> list[str]:
    if jsonschema is None:
        return []
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    return [e.message for e in validator.iter_errors(graph.to_dict())]


if HAS_TORCH:

    class _Block(nn.Module):
        def __init__(self, hidden: int, heads: int, ffn: int) -> None:
            super().__init__()
            self.heads = heads
            self.attn_norm = nn.RMSNorm(hidden)
            self.qkv = nn.Linear(hidden, 3 * hidden, bias=False)
            self.o_proj = nn.Linear(hidden, hidden, bias=False)
            self.mlp_norm = nn.LayerNorm(hidden)
            self.up = nn.Linear(hidden, ffn)
            self.down = nn.Linear(ffn, hidden)

        def forward(self, x):
            b, s, h = x.shape
            q, k, v = self.qkv(self.attn_norm(x)).split(h, dim=-1)
            q = q.view(b, s, self.heads, -1).transpose(1, 2)
            k = k.view(b, s, self.heads, -1).transpose(1, 2)
            v = v.view(b, s, self.heads, -1).transpose(1, 2)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + self.o_proj(a.transpose(1, 2).reshape(b, s, h))
            return x + self.down(F.silu(self.up(self.mlp_norm(x))))

    class _TinyLM(nn.Module):
        def __init__(self, n_layers: int = 3) -> None:
            super().__init__()
            self.embed = nn.Embedding(VOCAB, HIDDEN)
            self.layers = nn.ModuleList([_Block(HIDDEN, HEADS, FFN) for _ in range(n_layers)])
            self.norm = nn.RMSNorm(HIDDEN)
            self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)

        def forward(self, input_ids):
            x = self.embed(input_ids)
            for layer in self.layers:
                x = layer(x)
            return self.lm_head(self.norm(x))

    @torch.library.custom_op("roofsim_test::mystery", mutates_args=())
    def _mystery(x: torch.Tensor) -> torch.Tensor:
        return x * 2

    @_mystery.register_fake
    def _(x):
        return torch.empty_like(x)

    class _WithCustomOp(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(8, 8)

        def forward(self, x):
            return torch.ops.roofsim_test.mystery(self.proj(x))


def _spec_reference(n_layers: int) -> SimGraph:
    """Equivalent declarative graph (lm head expressed as a plain GEMM, like aten::linear)."""
    def t(name: str, shape: list[int | str], dtype: str = "fp32") -> TensorMeta:
        return TensorMeta(name=name, shape=shape, dtype=dtype)

    b = SpecGraphBuilder("tiny_spec")
    b.add_node(SimNode("embed", OpType.EMBEDDING, inputs=[t("ids", ["B", "S"], "int64")],
                       weights=[t("we", [VOCAB, HIDDEN])], outputs=[t("h", ["B", "S", HIDDEN])]))
    prev = "embed"
    for i in range(n_layers):
        ids = [f"l{i}_{j}" for j in range(len(BLOCK_OPS))]
        for nid, op in zip(ids, BLOCK_OPS, strict=True):
            b.add_node(SimNode(nid, OpType(op), inputs=[t("x", ["B", "S", HIDDEN])],
                               outputs=[t("y", ["B", "S", HIDDEN])]))
        for src, dst in zip([prev, *ids[:-1]], ids, strict=True):
            b.connect(src, dst)
        prev = ids[-1]
    b.add_node(SimNode("final_norm", OpType.NORM, outputs=[t("y", ["B", "S", HIDDEN])]))
    b.add_node(SimNode("head", OpType.GEMM, outputs=[t("logits", ["B", "S", VOCAB])]))
    b.connect(prev, "final_norm").connect("final_norm", "head")
    return b.build()


@unittest.skipUnless(HAS_TORCH, "torch not installed (pip install roofsim[fx])")
class OfflineCaptureTest(unittest.TestCase):
    N_LAYERS = 3
    DYN = {"input_ids": {0: "B", 1: "S"}}

    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = _TinyLM(self.N_LAYERS)
        self.ids = torch.randint(0, VOCAB, (2, 8))

    def _capture(self, **kwargs):
        from roofsim.frontends.fx_capture import capture_fx

        kwargs.setdefault("dynamic_shapes", self.DYN)
        return capture_fx(self.model, (self.ids,), **kwargs)

    def test_unfolded_capture_contract(self) -> None:
        for mode in ("export", "symbolic_trace"):
            with self.subTest(mode=mode):
                result = self._capture(trace_mode=mode, fold_layers=False)
                graph = result.graph
                self.assertEqual(result.report.trace_mode, mode)
                self.assertEqual(graph.source_frontend, "torch_fx_fake")
                self.assertEqual(graph.validate(), [])
                self.assertEqual(_schema_errors(graph), [])
                self.assertEqual(_multiset(graph), _expected_multiset(self.N_LAYERS))
                self.assertEqual(result.report.unmapped_ops, {})
                self.assertEqual(graph.layer_groups, [])
                # symbolic batch / sequence dims
                self.assertEqual(graph.symbolic_dims, {"B": "B", "S": "S"})
                embed = next(n for n in graph.nodes if n.op_type == OpType.EMBEDDING)
                self.assertEqual(embed.inputs[0].shape, ["B", "S"])
                self.assertEqual(embed.outputs[0].shape, ["B", "S", HIDDEN])
                # weights
                expected = sum(p.numel() * p.element_size() for p in self.model.parameters())
                self.assertEqual(_weight_bytes(graph), expected)
                self.assertTrue(all(w.dtype == "fp32" for n in graph.nodes for w in n.weights))
                # skipped ops bypassed: attention consumes the qkv GEMM directly
                attn = [n for n in graph.nodes if n.op_type == OpType.ATTENTION][0]
                preds = {e.src for e in graph.edges if e.dst == attn.node_id}
                self.assertEqual(len(preds), 1)
                pred = next(n for n in graph.nodes if n.node_id in preds)
                self.assertEqual(pred.op_type, OpType.GEMM)
                self.assertEqual(attn.attributes.get("attention_kind"), "mha")
                self.assertEqual(attn.attributes.get("num_q_heads"), HEADS)
                # specialization binds every symbolic dim
                spec = graph.specialize({"B": 4, "S": 16}, strict=True)
                self.assertEqual(spec.nodes[0].outputs[0].shape, [4, 16, HIDDEN])

    def test_save_load_round_trip(self) -> None:
        graph = self._capture().graph
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.simgraph.json"
            graph.save(path)
            loaded = SimGraph.load(path)
        self.assertEqual(loaded.to_dict(), graph.to_dict())
        self.assertEqual(loaded.validate(), [])

    def test_folded_vs_unfolded_parity(self) -> None:
        for mode in ("export", "symbolic_trace"):
            with self.subTest(mode=mode):
                flat = self._capture(trace_mode=mode, fold_layers=False).graph
                result = self._capture(trace_mode=mode, fold_layers=True)
                folded = result.graph
                self.assertEqual(folded.validate(), [])
                self.assertEqual(_schema_errors(folded), [])
                self.assertEqual(len(folded.layer_groups), 1)
                self.assertEqual(folded.layer_groups[0].repeat, self.N_LAYERS)
                grouped = [n for n in folded.nodes if n.layer_group_id is not None]
                self.assertEqual(sorted(n.op_type.value for n in grouped), sorted(BLOCK_OPS))
                expanded = folded.expand_layer_groups()
                self.assertEqual(_multiset(expanded), _multiset(flat))
                self.assertEqual(_weight_bytes(expanded), _weight_bytes(flat))
                self.assertEqual(result.report.folded_groups[0]["repeat"], self.N_LAYERS)

    def test_parity_with_spec_builder_graph(self) -> None:
        captured = self._capture(fold_layers=False).graph
        self.assertEqual(_multiset(captured), _multiset(_spec_reference(self.N_LAYERS)))

    def test_meta_device_module_allocates_no_parameter_memory(self) -> None:
        with torch.device("meta"):
            meta_model = _TinyLM(self.N_LAYERS)
        from roofsim.frontends.fx_capture import capture_fx

        for mode in ("export", "symbolic_trace"):
            with self.subTest(mode=mode):
                result = capture_fx(meta_model, (torch.empty(2, 8, dtype=torch.long, device="meta"),),
                                    dynamic_shapes=self.DYN, trace_mode=mode, fold_layers=False)
                self.assertEqual(_multiset(result.graph), _expected_multiset(self.N_LAYERS))
                expected = sum(p.numel() * p.element_size() for p in meta_model.parameters())
                self.assertEqual(_weight_bytes(result.graph), expected)
        self.assertTrue(all(p.is_meta for p in meta_model.parameters()))

    def test_bf16_dtype_mapping(self) -> None:
        model = _TinyLM(2).to(torch.bfloat16)
        from roofsim.frontends.fx_capture import capture_fx

        graph = capture_fx(model, (self.ids,), dynamic_shapes=self.DYN, fold_layers=False).graph
        gemms = [n for n in graph.nodes if n.op_type == OpType.GEMM]
        self.assertTrue(all(n.compute_dtype == "bf16" for n in gemms))
        self.assertTrue(all(w.dtype == "bf16" for n in gemms for w in n.weights))
        expected = sum(p.numel() * p.element_size() for p in model.parameters())
        self.assertEqual(_weight_bytes(graph), expected)

    def test_static_shapes_without_dynamic_dims(self) -> None:
        graph = self._capture(dynamic_shapes=None, fold_layers=False).graph
        self.assertEqual(graph.symbolic_dims, {})
        self.assertEqual(graph.nodes[0].outputs[0].shape, [2, 8, HIDDEN])

    def test_export_failure_falls_back_to_symbolic_trace(self) -> None:
        from roofsim.frontends import fx_capture

        with mock.patch.object(fx_capture, "_trace_export", side_effect=RuntimeError("boom")):
            result = self._capture(fold_layers=False)
        self.assertEqual(result.report.trace_mode, "symbolic_trace")
        self.assertTrue(any("boom" in w for w in result.report.warnings))
        self.assertEqual(_multiset(result.graph), _expected_multiset(self.N_LAYERS))

    def test_unmapped_ops_reported_or_raise_in_strict_mode(self) -> None:
        from roofsim.frontends.fx_capture import CaptureError, capture_fx

        model, x = _WithCustomOp(), torch.randn(3, 8)
        result = capture_fx(model, (x,), dynamic_shapes={"x": {0: "B"}}, fold_layers=False)
        custom = [n for n in result.graph.nodes if n.op_type == OpType.CUSTOM]
        self.assertEqual(len(custom), 1)
        self.assertEqual(custom[0].attributes["original_target"], "roofsim_test::mystery")
        self.assertEqual(result.report.unmapped_ops, {"roofsim_test::mystery": 1})
        self.assertEqual(result.graph.validate(), [])
        with self.assertRaises(CaptureError):
            capture_fx(model, (x,), dynamic_shapes={"x": {0: "B"}}, strict=True)
        # A JSON rule maps the custom op without touching Python code.
        registry = default_registry()
        registry.load_rules([{"pattern": "roofsim_test::*", "match": "glob",
                              "canonical_op": "elementwise",
                              "default_attributes": {"elementwise_kind": "scale"}}])
        mapped = capture_fx(model, (x,), dynamic_shapes={"x": {0: "B"}}, registry=registry,
                            strict=True).graph
        node = next(n for n in mapped.nodes if n.attributes.get("source_op") == "roofsim_test::mystery")
        self.assertEqual(node.op_type, OpType.ELEMENTWISE)
        self.assertEqual(node.attributes["elementwise_kind"], "scale")

    def test_skip_rule_passes_tensors_through(self) -> None:
        registry = default_registry()
        registry.register(OpMappingRule("aten::silu", skip=True))
        graph = self._capture(registry=registry, fold_layers=False).graph
        counts = _multiset(graph)
        self.assertEqual(counts["activation"], 0)
        for up, down in zip(
            [n for n in graph.nodes if n.outputs and n.outputs[0].shape[-1] == FFN],
            [n for n in graph.nodes if n.inputs and n.inputs[0].shape[-1] == FFN], strict=True,
        ):
            self.assertIn((up.node_id, down.node_id), {(e.src, e.dst) for e in graph.edges})

    def test_attribute_extractor_failure_is_recorded(self) -> None:
        def broken(_ctx):
            raise KeyError("bad extractor")

        registry = default_registry()
        registry.register(OpMappingRule("aten::linear", OpType.GEMM, attribute_extractor=broken))
        result = self._capture(registry=registry, fold_layers=False)
        self.assertTrue(any("bad extractor" in w for w in result.report.warnings))
        self.assertEqual(_multiset(result.graph), _expected_multiset(self.N_LAYERS))

    def test_tied_weights_counted_once(self) -> None:
        self.model.lm_head.weight = self.model.embed.weight
        result = self._capture(fold_layers=False)
        graph = result.graph
        unique = {id(p): p for p in self.model.parameters()}.values()
        self.assertEqual(_weight_bytes(graph), sum(p.numel() * p.element_size() for p in unique))
        head = graph.nodes[-1]
        self.assertEqual(head.op_type, OpType.GEMM)
        self.assertEqual(head.weights, [])
        self.assertEqual(len(head.attributes["tied_weights"]), 1)
        self.assertIn([VOCAB, HIDDEN], [t.shape for t in head.inputs])

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            self._capture(trace_mode="jit")
        with self.assertRaises(ValueError):
            self._capture(dynamic_shapes={"not_an_arg": {0: "B"}})


@unittest.skipUnless(HAS_TORCH, "torch not installed (pip install roofsim[fx])")
class CompileBackendTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        torch._dynamo.reset()
        self.model = _TinyLM(2).eval()
        self.ids = torch.randint(0, VOCAB, (2, 8))

    def tearDown(self) -> None:
        torch._dynamo.reset()

    def test_compile_matches_eager_and_dumps_simgraph(self) -> None:
        from roofsim.frontends.runtime_hook import load_manifest, make_roofsim_compile_backend

        with tempfile.TemporaryDirectory() as tmp:
            backend = make_roofsim_compile_backend(tmp, framework="vllm")
            compiled = torch.compile(self.model, backend=backend, dynamic=True)
            with torch.no_grad():
                self.assertTrue(torch.equal(compiled(self.ids), self.model(self.ids)))
                other = torch.randint(0, VOCAB, (3, 5))
                self.assertTrue(torch.equal(compiled(other), self.model(other)))
            manifest = load_manifest(tmp)
            self.assertEqual(manifest["framework"], "vllm")
            self.assertGreaterEqual(manifest["num_subgraphs"], 1)
            files = sorted(Path(tmp).glob("vllm_subgraph_*.simgraph.json"))
            self.assertGreaterEqual(len(files), 1)
            entry = manifest["subgraphs"][0]
            self.assertEqual(entry["status"], "ok")
            self.assertEqual(entry["index"], 0)
            self.assertEqual(entry["unmapped_ops"], {})
            graph = SimGraph.load(Path(tmp) / entry["file"])
            self.assertEqual(entry["num_nodes"], len(graph.nodes))
            self.assertEqual(graph.validate(), [])
            self.assertEqual(_schema_errors(graph), [])
            self.assertEqual(graph.source_frontend, "vllm_runtime_hook")
            self.assertEqual(_multiset(graph), _expected_multiset(2))
            expected = sum(p.numel() * p.element_size() for p in self.model.parameters())
            self.assertEqual(_weight_bytes(graph), expected)
            self.assertIn("embed.weight", {w.name for n in graph.nodes for w in n.weights})

    def test_registry_failure_does_not_break_host_model(self) -> None:
        from roofsim.frontends.runtime_hook import load_manifest, make_roofsim_compile_backend

        class ExplodingRegistry(CanonicalOpRegistry):
            def resolve(self, target_name):  # noqa: ANN001
                raise RuntimeError("injected registry failure")

        with tempfile.TemporaryDirectory() as tmp:
            backend = make_roofsim_compile_backend(tmp, registry=ExplodingRegistry())
            compiled = torch.compile(self.model, backend=backend)
            with torch.no_grad():
                self.assertTrue(torch.equal(compiled(self.ids), self.model(self.ids)))
            manifest = load_manifest(tmp)
            self.assertGreaterEqual(manifest["num_subgraphs"], 1)
            entry = manifest["subgraphs"][0]
            self.assertEqual(entry["status"], "error")
            self.assertIn("injected registry failure", entry["error"])
            self.assertEqual(list(Path(tmp).glob("*.simgraph.json")), [])

    def test_fallback_backend_is_used(self) -> None:
        from roofsim.frontends.runtime_hook import make_roofsim_compile_backend

        calls: list[int] = []

        def fallback(gm, example_inputs):
            calls.append(len(example_inputs))
            return gm.forward

        with tempfile.TemporaryDirectory() as tmp:
            backend = make_roofsim_compile_backend(tmp, fallback_backend=fallback)
            compiled = torch.compile(self.model, backend=backend)
            with torch.no_grad():
                self.assertTrue(torch.equal(compiled(self.ids), self.model(self.ids)))
            self.assertGreaterEqual(len(calls), 1)
            self.assertTrue(list(Path(tmp).glob("generic_subgraph_0.simgraph.json")))

    def test_thread_safe_index_allocation(self) -> None:
        import torch.fx as fx

        from roofsim.frontends.runtime_hook import load_manifest, make_roofsim_compile_backend

        gm = fx.symbolic_trace(nn.Sequential(nn.Linear(4, 4), nn.ReLU()))
        with tempfile.TemporaryDirectory() as tmp:
            backend = make_roofsim_compile_backend(tmp)
            results: list[object] = []
            threads = [threading.Thread(target=lambda: results.append(backend(gm, [torch.randn(2, 4)])))
                       for _ in range(16)]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
            manifest = load_manifest(tmp)
            self.assertEqual([e["index"] for e in manifest["subgraphs"]], list(range(16)))
            self.assertEqual(len(list(Path(tmp).glob("generic_subgraph_*.simgraph.json"))), 16)
            self.assertTrue(all(callable(r) for r in results))

    def test_weight_key_from_source(self) -> None:
        from roofsim.frontends.runtime_hook import weight_key_from_source

        self.assertEqual(
            weight_key_from_source("L['self']._modules['layers']._modules['0']._parameters['weight']"),
            "layers.0.weight",
        )
        self.assertEqual(weight_key_from_source("L['self'].layers[0]._buffers['cos']"), "layers.0.cos")
        self.assertIsNone(weight_key_from_source("L['input_ids']"))


if __name__ == "__main__":
    unittest.main()
