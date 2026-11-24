"""Structural Coverage Matrix tests (Milestone M2-04, Agent B / QA).

Exercises the four lightweight reference models under ``tests/fixtures/models``:

* Mini Dense GQA            -- ``gemm`` / ``attention`` / ``norm`` / ``activation``
* Mini Sparse MoE           -- ``moe_router`` / ``grouped_gemm``
* Mini MLA+Sparse Hybrid    -- ``sparse_indexer`` / ``gemm`` / ``kv_share`` edges
* Mini Multimodal VLM       -- ``vision`` stage + Aligner + ``decoder`` stage

Runs on the pure standard library. When PyTorch is importable (e.g. the
``sglang-v41`` environment) the optional tiny ``nn.Module`` counterparts are
forwarded on dummy tensors and FX-traced (observations are recorded).
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
TESTS = ROOT / "tests"
for _p in (str(SRC), str(TESTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fixtures import models as fixtures  # noqa: E402
from roofsim.ir.simgraph import OpType, SimGraph  # noqa: E402

SCHEMA_PATH = ROOT / "schemas" / "simgraph.schema.json"


class TestStructuralMatrixGraphs(unittest.TestCase):
    """Pure-stdlib structural invariants over the whole coverage matrix."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.graphs = fixtures.build_all_simgraphs()
        cls.names = sorted(cls.graphs)

    # -- registry ----------------------------------------------------------
    def test_registry_has_exactly_four_fixtures(self) -> None:
        self.assertEqual(len(fixtures.FIXTURES), 4)
        self.assertEqual(
            set(fixtures.FIXTURES),
            {"mini_dense_gqa", "mini_sparse_moe", "mini_mla_sparse", "mini_vlm"},
        )
        self.assertEqual(len(fixtures.all_fixtures()), 4)
        for module in fixtures.all_fixtures():
            self.assertTrue(callable(module.build_simgraph))
            self.assertTrue(callable(module.build_torch_module))

    # -- validation & serialization ---------------------------------------
    def test_all_simgraphs_validate_with_zero_errors(self) -> None:
        for name, graph in self.graphs.items():
            with self.subTest(model=name):
                self.assertIsInstance(graph, SimGraph)
                self.assertEqual(graph.validate(), [])
                self.assertEqual(graph.schema_version, "0.1")
                self.assertEqual(graph.source_frontend, "declarative_spec")
                self.assertEqual(graph.graph_id, name)
                self.assertTrue(graph.symbolic_dims, "symbolic_dims must be populated")
                self.assertTrue(graph.nodes, "graph must contain nodes")

    def test_all_simgraphs_roundtrip_via_simgraph_json(self) -> None:
        for name, graph in self.graphs.items():
            with self.subTest(model=name):
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / f"{name}.simgraph.json"
                    graph.save(path)
                    self.assertTrue(path.exists())
                    reloaded = SimGraph.load(path)
                    self.assertEqual(reloaded.validate(), [])
                    self.assertEqual(reloaded.to_dict(), graph.to_dict())
                    # JSON document must be plain serializable (no torch objects).
                    json.loads(path.read_text(encoding="utf-8"))

    def test_all_simgraphs_validate_against_json_schema(self) -> None:
        try:
            import jsonschema  # type: ignore
        except ImportError:  # pragma: no cover - optional dev dependency
            self.skipTest("jsonschema not installed; structural validate() already ran")
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        for name, graph in self.graphs.items():
            with self.subTest(model=name):
                jsonschema.validate(instance=graph.to_dict(), schema=schema)

    # -- canonical op coverage --------------------------------------------
    def test_matrix_op_coverage(self) -> None:
        union = set()
        for graph in self.graphs.values():
            union.update(node.op_type.value for node in graph.nodes)
        missing = fixtures.EXPECTED_OP_TYPES - union
        self.assertFalse(missing, f"Matrix missing canonical OpTypes: {sorted(missing)}")

        valid = {op.value for op in OpType}
        self.assertTrue(union <= valid, f"Unknown OpTypes: {sorted(union - valid)}")

    def test_per_model_op_coverage(self) -> None:
        required = {
            "mini_dense_gqa": {"gemm", "attention", "norm", "activation", "lm_head"},
            "mini_sparse_moe": {"gemm", "grouped_gemm", "moe_router", "attention"},
            "mini_mla_sparse": {
                "gemm",
                "attention",
                "sparse_indexer",
                "moe_router",
                "grouped_gemm",
            },
            "mini_vlm": {"gemm", "attention", "activation", "embedding", "lm_head"},
        }
        for name, ops in required.items():
            actual = {node.op_type.value for node in self.graphs[name].nodes}
            with self.subTest(model=name):
                self.assertTrue(ops <= actual, f"{name} missing: {sorted(ops - actual)}")

    # -- layer-group stages & phase gating --------------------------------
    def test_layer_group_stage_coverage(self) -> None:
        stages = set()
        for graph in self.graphs.values():
            stages.update(group.stage for group in graph.layer_groups)
        self.assertEqual(stages, set(fixtures.EXPECTED_STAGES))

        vlm_stages = {g.stage for g in self.graphs["mini_vlm"].layer_groups}
        self.assertIn("vision", vlm_stages)
        self.assertIn("decoder", vlm_stages)

        mla_stages = {g.stage for g in self.graphs["mini_mla_sparse"].layer_groups}
        self.assertIn("encoder", mla_stages)
        self.assertIn("decoder", mla_stages)

    def test_active_in_phases_are_valid_and_exercised(self) -> None:
        seen: set[str] = set()
        for name, graph in self.graphs.items():
            for group in graph.layer_groups:
                with self.subTest(model=name, group=group.group_id):
                    self.assertTrue(group.active_in_phases)
                    self.assertTrue(set(group.active_in_phases) <= {"prefill", "decode"})
                    seen.update(group.active_in_phases)

        self.assertEqual(seen, {"prefill", "decode"})

        mla = {
            g.group_id: g.active_in_phases for g in self.graphs["mini_mla_sparse"].layer_groups
        }
        self.assertEqual(mla["encoder_layer"], ["prefill"])
        self.assertEqual(mla["decoder_layer"], ["prefill", "decode"])
        self.assertNotIn("decode", mla["encoder_layer"])

    # -- attention / MoE structural invariants ---------------------------
    def test_kv_share_edges_reference_attention_nodes(self) -> None:
        found = False
        for name, graph in self.graphs.items():
            node_by_id = {n.node_id: n for n in graph.nodes}
            kv_edges = [e for e in graph.edges if e.edge_kind == "kv_share"]
            for edge in kv_edges:
                found = True
                with self.subTest(model=name, edge=(edge.src, edge.dst)):
                    self.assertIn(edge.src, node_by_id)
                    self.assertIn(edge.dst, node_by_id)
                    self.assertEqual(node_by_id[edge.src].op_type, OpType.ATTENTION)
                    self.assertEqual(node_by_id[edge.dst].op_type, OpType.ATTENTION)
        self.assertTrue(found, "Expected at least one kv_share edge in the matrix")

        mla_edges = [
            (e.src, e.dst)
            for e in self.graphs["mini_mla_sparse"].edges
            if e.edge_kind == "kv_share"
        ]
        self.assertEqual(mla_edges, [("enc_mla_attn", "dec_mla_attn")])

    def test_attention_attributes_are_canonical(self) -> None:
        kinds = set()
        for name, graph in self.graphs.items():
            for node in graph.nodes:
                if node.op_type is OpType.ATTENTION:
                    kind = node.attributes.get("attention_kind")
                    with self.subTest(model=name, node=node.node_id):
                        self.assertIn(kind, {"mha", "gqa", "mla", "swa", "sparse"})
                    kinds.add(kind)
        self.assertEqual(kinds, {"mha", "gqa", "mla", "swa"})

    def test_moe_router_and_grouped_gemm_are_consistent(self) -> None:
        for name in ("mini_sparse_moe", "mini_mla_sparse"):
            graph = self.graphs[name]
            routers = [n for n in graph.nodes if n.op_type is OpType.MOE_ROUTER]
            grouped = [n for n in graph.nodes if n.op_type is OpType.GROUPED_GEMM]
            with self.subTest(model=name):
                self.assertEqual(len(routers), 1)
                self.assertEqual(len(grouped), 1)
                router_attrs = routers[0].attributes
                grouped_attrs = grouped[0].attributes
                self.assertLessEqual(router_attrs["top_k"], router_attrs["n_routed_experts"])
                self.assertEqual(router_attrs["top_k"], grouped_attrs["top_k"])
                self.assertEqual(
                    router_attrs["n_routed_experts"], grouped_attrs["n_routed_experts"]
                )
                # The router must gate the grouped GEMM via a control edge.
                self.assertIn(
                    (routers[0].node_id, grouped[0].node_id),
                    {(e.src, e.dst) for e in graph.edges},
                )

    def test_sparse_indexer_feeds_attention(self) -> None:
        graph = self.graphs["mini_mla_sparse"]
        indexers = {n.node_id for n in graph.nodes if n.op_type is OpType.SPARSE_INDEXER}
        self.assertEqual(indexers, {"enc_sparse_indexer", "dec_sparse_indexer"})
        for indexer in indexers:
            dsts = [e.dst for e in graph.edges if e.src == indexer]
            self.assertTrue(dsts, f"{indexer} must feed an attention/control consumer")


class TestStructuralMatrixTorch(unittest.TestCase):
    """Optional tiny PyTorch counterparts (skipped cleanly without torch)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.has_torch = fixtures.mini_dense_gqa.HAS_TORCH
        cls.torch = fixtures.mini_dense_gqa.torch

    def setUp(self) -> None:
        if not self.has_torch:
            self.skipTest("torch not installed; pure-stdlib structural tests still run")

    def test_torch_modules_forward_with_expected_shapes(self) -> None:
        torch = self.torch
        modules = fixtures.build_all_torch_modules()
        dummy = fixtures.build_all_dummy_inputs()
        for name, module in modules.items():
            with self.subTest(model=name):
                self.assertIsNotNone(module)
                self.assertIsNotNone(dummy[name])
                module.eval()
                with torch.no_grad():
                    start = time.perf_counter()
                    out = module(**dummy[name])
                    elapsed = time.perf_counter() - start
                self.assertGreater(out.numel(), 0)
                self.assertTrue(torch.isfinite(out).all().item(), "non-finite forward output")
                self.assertLess(elapsed, 1.0, f"{name} forward took {elapsed:.3f}s (>1s)")
                self._assert_output_shape(name, out.shape, dummy[name])

    def _assert_output_shape(self, name: str, shape, inputs) -> None:
        cfg = fixtures.get_fixture(name).DEFAULT_CONFIG
        vocab = cfg["vocab_size"]
        if name == "mini_vlm":
            patches = (cfg["image_size"] // cfg["patch_size"]) ** 2
            expected = (cfg["batch_size"], patches + cfg["seq_len"], vocab)
        else:
            expected = (cfg["batch_size"], cfg["seq_len"], vocab)
        self.assertEqual(tuple(shape), expected)

    def test_parameters_are_tiny(self) -> None:
        for name, module in fixtures.build_all_torch_modules().items():
            with self.subTest(model=name):
                n_params = sum(p.numel() for p in module.parameters())
                self.assertGreater(n_params, 0)
                self.assertLess(n_params, 1_000_000, f"{name} is not lightweight: {n_params}")

    def test_fx_tracing_observations(self) -> None:
        """Capture each module with torch.fx; record the mode or limitation.

        ``symbolic_trace`` cannot materialise data-dependent masks such as
        ``torch.ones(s, s, ...)`` where ``s`` is a symbolic ``Proxy``, so we
        fall back to ``make_fx`` with the fixture dummy inputs (the same FX
        capture path RoofSim's offline FakeTensor frontend relies on) and
        record both observations.
        """
        import torch.fx as fx
        from torch.fx.experimental.proxy_tensor import make_fx

        dummies = fixtures.build_all_dummy_inputs()
        observations: dict[str, dict] = {}
        for name, module in fixtures.build_all_torch_modules().items():
            try:
                traced = fx.symbolic_trace(module)
                observations[name] = {
                    "traced": True,
                    "mode": "symbolic_trace",
                    "graph_nodes": len(list(traced.graph.nodes)),
                }
            except Exception as sym_exc:  # noqa: BLE001 - recorded below
                try:
                    graph_module = make_fx(module)(*dummies[name].values())
                    observations[name] = {
                        "traced": True,
                        "mode": "make_fx",
                        "graph_nodes": len(list(graph_module.graph.nodes)),
                        "symbolic_trace_limitation": f"{type(sym_exc).__name__}: {sym_exc}",
                    }
                except Exception as fx_exc:  # noqa: BLE001 - recorded below
                    observations[name] = {
                        "traced": False,
                        "symbolic_trace_error": f"{type(sym_exc).__name__}: {sym_exc}",
                        "make_fx_error": f"{type(fx_exc).__name__}: {fx_exc}",
                    }

        self.assertEqual(set(observations), set(fixtures.FIXTURES))
        for name, obs in observations.items():
            self.assertIn("traced", obs)
            self.assertTrue(obs.get("graph_nodes", 0) > 0, f"{name} produced an empty FX graph")
        print("\n[FX tracing observations]")
        for name, obs in observations.items():
            print(f"  {name}: {obs}")


if __name__ == "__main__":
    unittest.main()
