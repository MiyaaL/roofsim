"""Structural Coverage Matrix tests (Milestone M2-04, Agent B / QA).

Exercises the four lightweight reference models under ``tests/fixtures/models``:

* Mini Dense GQA            -- ``gemm`` / ``attention`` / ``norm`` / ``activation``
* Mini Sparse MoE           -- ``moe_router`` / ``grouped_gemm``
* Mini MLA+Sparse Hybrid    -- ``sparse_indexer`` / ``gemm`` / ``kv_share`` edges
* Mini Multimodal VLM       -- ``vision`` stage + Aligner + ``decoder`` stage

Runs on the pure standard library. When PyTorch is importable (e.g. the
local ``roofsim-dev`` test environment) the optional tiny ``nn.Module`` counterparts are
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

from fixtures import hardware_matrix, parallelism_matrix  # noqa: E402
from fixtures import models as fixtures  # noqa: E402
from roofsim.cost.roofline import kv_cache_inputs, node_kv_cache_bytes  # noqa: E402
from roofsim.hardware.topology import ClusterTopology  # noqa: E402
from roofsim.ir.simgraph import OpType, SimGraph, evaluate_dimension  # noqa: E402

SCHEMA_PATH = ROOT / "schemas" / "simgraph.schema.json"
CLUSTER_SCHEMA_PATH = ROOT / "schemas" / "cluster_hardware.schema.json"
DEPLOYMENT_SCHEMA_PATH = ROOT / "schemas" / "deployment.schema.json"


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

    def test_decoder_attention_declares_kv_cache(self) -> None:
        """Every causal GQA / MLA attention declares a ``[B, S_ctx, F]`` KV cache (#38).

        ``F`` matches the attention attributes: ``2 * num_kv_heads * head_dim``
        for GQA (K and V), ``kv_lora_rank + qk_rope_head_dim`` for the MLA
        latent cache.  Bidirectional ViT / sliding-window encoder branches are
        exempt.  The declared bytes scale linearly with ``S_ctx``.
        """
        for name, graph in self.graphs.items():
            attn = [
                n for n in graph.nodes
                if n.op_type is OpType.ATTENTION and n.attributes.get("attention_kind") in {"gqa", "mla"}
            ]
            self.assertTrue(attn, name)
            ints = {k: v for k, v in graph.symbolic_dims.items() if isinstance(v, int)}
            for node in attn:
                caches = kv_cache_inputs(node)
                with self.subTest(model=name, node=node.node_id):
                    self.assertEqual(len(caches), 1)
                    cache = caches[0]
                    self.assertEqual(cache.shape[:2], ["B", "S_ctx"])
                    self.assertEqual(len(cache.shape), 3)
                    a = node.attributes
                    if a["attention_kind"] == "gqa":
                        feature = 2 * a["num_kv_heads"] * a["head_dim"]
                    else:
                        feature = a["kv_lora_rank"] + a["qk_rope_head_dim"]
                    self.assertEqual(evaluate_dimension(cache.shape[2], ints), feature)
                    one = node_kv_cache_bytes(node, {**ints, "B": 2, "S_ctx": 1024})
                    two = node_kv_cache_bytes(node, {**ints, "B": 2, "S_ctx": 2048})
                    self.assertGreater(one, 0.0)
                    self.assertEqual(two, 2 * one)

        # MLA: the decoder reads the encoder's latent cache through the kv_share edge.
        mla = self.graphs["mini_mla_sparse"]
        share = [e.tensor_name for e in mla.edges if e.edge_kind == "kv_share"]
        by_id = {n.node_id: n for n in mla.nodes}
        for nid in ("enc_mla_attn", "dec_mla_attn"):
            self.assertEqual([t.name for t in kv_cache_inputs(by_id[nid])], share)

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


class TestCrossChipMatrix(unittest.TestCase):
    """Per-model x per-chip invariants across B300 / H200 / H100 / H20."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.chip_matrix = hardware_matrix.build_chip_matrix()
        cls.graphs = fixtures.build_all_simgraphs()

    def _profile(self, chip: str) -> dict:
        return self.chip_matrix[chip]["chip_profiles"][chip]

    # -- matrix completeness (omitting ANY chip must fail) -----------------
    def test_all_required_chips_are_present(self) -> None:
        self.assertEqual(
            set(hardware_matrix.REQUIRED_CHIPS), {"B300", "H200", "H100", "H20"}
        )
        # Set equality, not just subset: a missing chip must break this test.
        self.assertEqual(set(self.chip_matrix), set(hardware_matrix.REQUIRED_CHIPS))
        self.assertTrue(set(hardware_matrix.REQUIRED_CHIPS) <= set(self.chip_matrix))
        self.assertEqual(hardware_matrix.validate_chip_matrix(self.chip_matrix), [])

    def test_chip_topologies_validate_structurally(self) -> None:
        for chip, topology in self.chip_matrix.items():
            with self.subTest(chip=chip):
                cluster = ClusterTopology.from_dict(topology)
                self.assertEqual(cluster.validate(), [])
                self.assertEqual(cluster.schema_version, "0.1")
                self.assertIn(chip, cluster.chip_profiles)
                self.assertEqual(topology["chip_profiles"][chip], hardware_matrix.CHIP_PROFILES[chip])

    def test_chip_topologies_validate_against_json_schema(self) -> None:
        try:
            import jsonschema  # type: ignore
        except ImportError:  # pragma: no cover - optional dev dependency
            self.skipTest("jsonschema not installed; ClusterTopology.validate() already ran")
        schema = json.loads(CLUSTER_SCHEMA_PATH.read_text(encoding="utf-8"))
        for chip, topology in self.chip_matrix.items():
            with self.subTest(chip=chip):
                jsonschema.validate(instance=topology, schema=schema)

    def test_chip_spec_values_and_precision_capabilities(self) -> None:
        expected = {
            "B300": dict(fp4_cap="native", fp4=10.0, fp8=5.0, capacity=288.0, bandwidth=8.0),
            "H200": dict(fp4_cap="dequant_to_fp8", fp4=0.0, fp8=1.979, capacity=141.0, bandwidth=4.8),
            "H100": dict(fp4_cap="dequant_to_fp8", fp4=0.0, fp8=1.979, capacity=80.0, bandwidth=3.35),
            "H20": dict(fp4_cap="dequant_to_fp8", fp4=0.0, fp8=0.296, capacity=96.0, bandwidth=4.0),
        }
        for chip, spec in expected.items():
            profile = self._profile(chip)
            with self.subTest(chip=chip):
                self.assertEqual(profile["precision_capabilities"]["fp4"], spec["fp4_cap"])
                self.assertAlmostEqual(profile["compute_pflops"]["fp4"], spec["fp4"])
                self.assertAlmostEqual(profile["compute_pflops"]["fp8"], spec["fp8"])
                self.assertAlmostEqual(profile["hbm"]["capacity_gb"], spec["capacity"])
                self.assertAlmostEqual(profile["hbm"]["bandwidth_tbps"], spec["bandwidth"])

    def test_b300_is_blackwell_ultra_with_nvlink5(self) -> None:
        b300 = self._profile("B300")
        self.assertEqual(b300["architecture"], "blackwell_sm103")

        node_profiles = self.chip_matrix["B300"]["node_profiles"]
        self.assertEqual(len(node_profiles), 1)
        (fabric,) = [
            profile["intra_node_fabric"] for profile in node_profiles.values()
        ]
        self.assertEqual(fabric["type"], "nvlink5")
        self.assertAlmostEqual(fabric["unidir_tbps"], 0.9)

        # Hopper chips stay on NVLink 4 and must be strictly slower than B300.
        for chip in ("H200", "H100", "H20"):
            hopper_fabric = next(
                iter(self.chip_matrix[chip]["node_profiles"].values())
            )["intra_node_fabric"]
            with self.subTest(chip=chip):
                self.assertEqual(hopper_fabric["type"], "nvlink4")
                self.assertAlmostEqual(hopper_fabric["unidir_tbps"], 0.45)
                self.assertGreater(fabric["unidir_tbps"], hopper_fabric["unidir_tbps"])

    # -- FP4 precision-capability invariants ------------------------------
    def test_fp4_models_actually_carry_fp4_weights(self) -> None:
        actual_fp4_models = set()
        for name, graph in self.graphs.items():
            dtypes = {
                (weight.quant_recipe or weight.dtype)
                for node in graph.nodes
                for weight in node.weights
            }
            if "fp4" in dtypes:
                actual_fp4_models.add(name)
        self.assertTrue(
            hardware_matrix.FP4_MODELS <= actual_fp4_models,
            f"Expected FP4 weights in {sorted(hardware_matrix.FP4_MODELS)}, "
            f"found {sorted(actual_fp4_models)}",
        )
        for model in hardware_matrix.FP4_MODELS:
            self.assertEqual(hardware_matrix.MODEL_WEIGHT_PRECISION[model], "fp4")

    def test_fp4_models_native_on_b300_and_dequant_on_hoppers(self) -> None:
        for model in hardware_matrix.FP4_MODELS:
            for chip in hardware_matrix.REQUIRED_CHIPS:
                profile = self._profile(chip)
                capability = profile["precision_capabilities"]["fp4"]
                effective = hardware_matrix.effective_compute_pflops(profile, "fp4")
                with self.subTest(model=model, chip=chip):
                    if chip == "B300":
                        self.assertEqual(capability, "native")
                        self.assertAlmostEqual(effective, 10.0)
                    else:
                        self.assertEqual(capability, "dequant_to_fp8")
                        self.assertAlmostEqual(
                            effective, profile["compute_pflops"]["fp8"]
                        )
                    self.assertGreater(effective, 0.0, "effective compute must be positive")

    def test_every_model_has_positive_effective_compute_on_every_chip(self) -> None:
        for model, precision in hardware_matrix.MODEL_WEIGHT_PRECISION.items():
            for chip in hardware_matrix.REQUIRED_CHIPS:
                effective = hardware_matrix.effective_compute_pflops(
                    self._profile(chip), precision
                )
                with self.subTest(model=model, chip=chip, precision=precision):
                    self.assertGreater(effective, 0.0)

    # -- cross-chip physical ordering invariants --------------------------
    def test_cross_chip_physical_ordering(self) -> None:
        capacity = {
            chip: self._profile(chip)["hbm"]["capacity_gb"]
            for chip in hardware_matrix.REQUIRED_CHIPS
        }
        bandwidth = {
            chip: self._profile(chip)["hbm"]["bandwidth_tbps"]
            for chip in hardware_matrix.REQUIRED_CHIPS
        }
        fp8 = {
            chip: self._profile(chip)["compute_pflops"]["fp8"]
            for chip in hardware_matrix.REQUIRED_CHIPS
        }
        # HBM capacity: B300 > H200 > H20 > H100
        self.assertGreater(capacity["B300"], capacity["H200"])
        self.assertGreater(capacity["H200"], capacity["H20"])
        self.assertGreater(capacity["H20"], capacity["H100"])
        # HBM bandwidth: B300 > H200 > H20 > H100
        self.assertGreater(bandwidth["B300"], bandwidth["H200"])
        self.assertGreater(bandwidth["H200"], bandwidth["H20"])
        self.assertGreater(bandwidth["H20"], bandwidth["H100"])
        # FP8 compute: B300 > H200 == H100 > H20
        self.assertGreater(fp8["B300"], fp8["H200"])
        self.assertAlmostEqual(fp8["H200"], fp8["H100"])
        self.assertGreater(fp8["H100"], fp8["H20"])

    # -- omission detection guards ----------------------------------------
    def test_omitting_any_chip_is_detected(self) -> None:
        for chip in hardware_matrix.REQUIRED_CHIPS:
            with self.subTest(omitted=chip):
                broken = {
                    name: topo
                    for name, topo in self.chip_matrix.items()
                    if name != chip
                }
                errors = hardware_matrix.validate_chip_matrix(broken)
                self.assertTrue(errors, f"omitting {chip} was not detected")
                self.assertTrue(any(chip in err for err in errors), errors)

    def test_omitting_all_but_one_chip_is_detected(self) -> None:
        broken = {"B300": self.chip_matrix["B300"]}
        errors = hardware_matrix.validate_chip_matrix(broken)
        self.assertTrue(errors)
        joined = " ".join(errors)
        for chip in ("H200", "H100", "H20"):
            self.assertIn(chip, joined)


class TestCrossParallelismMatrix(unittest.TestCase):
    """TP / EP / P-D structural coverage plus omission-detection guards."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.model_graphs = fixtures.build_all_simgraphs()
        cls.pd_graph = parallelism_matrix.build_pd_simgraph()
        cls.graphs = {**cls.model_graphs, "mini_pd_disaggregated": cls.pd_graph}
        cls.deployments = parallelism_matrix.build_deployments()

    def _ep_nodes(self, name: str):
        graph = self.model_graphs[name]
        return [
            node
            for node in graph.nodes
            if node.op_type is OpType.COLLECTIVE
            and node.attributes.get("collective_kind") == "all_to_all"
        ]

    # -- strategy & primitive completeness --------------------------------
    def test_all_required_strategies_declared(self) -> None:
        self.assertEqual(
            set(parallelism_matrix.REQUIRED_PARALLELISM_STRATEGIES), {"TP", "EP", "P-D"}
        )
        self.assertEqual(set(self.deployments), {"TP", "EP", "P-D"})
        self.assertEqual(
            parallelism_matrix.validate_parallelism_matrix(self.graphs, self.deployments), []
        )

    def test_tp_all_reduce_primitive_present(self) -> None:
        kinds = parallelism_matrix.collect_collective_kinds(self.model_graphs)
        self.assertIn("all_reduce", kinds)
        dense = self.model_graphs["mini_dense_gqa"]
        all_reduce = [
            node
            for node in dense.nodes
            if node.op_type is OpType.COLLECTIVE
            and node.attributes.get("collective_kind") == "all_reduce"
        ]
        self.assertTrue(all_reduce, "mini_dense_gqa must exercise a TP all_reduce")
        self.assertTrue(all(node.attributes.get("tp_size", 1) > 1 for node in all_reduce))

    def test_ep_all_to_all_wraps_routed_experts(self) -> None:
        for name in ("mini_sparse_moe", "mini_mla_sparse"):
            graph = self.model_graphs[name]
            ep_nodes = self._ep_nodes(name)
            with self.subTest(model=name):
                self.assertEqual(len(ep_nodes), 2, "EP needs dispatch + combine collectives")
                phases = {node.attributes.get("phase") for node in ep_nodes}
                self.assertEqual(phases, {"dispatch", "combine"})
                self.assertTrue(all(node.attributes.get("ep_size", 1) > 1 for node in ep_nodes))

                grouped = next(
                    node for node in graph.nodes if node.op_type is OpType.GROUPED_GEMM
                )
                edges = {(edge.src, edge.dst) for edge in graph.edges}
                dispatch = next(n for n in ep_nodes if n.attributes["phase"] == "dispatch")
                combine = next(n for n in ep_nodes if n.attributes["phase"] == "combine")
                self.assertIn((dispatch.node_id, grouped.node_id), edges)
                self.assertIn((grouped.node_id, combine.node_id), edges)

    def test_pd_kv_transfer_bridges_prefill_to_decode(self) -> None:
        kv_nodes = [
            node for node in self.pd_graph.nodes if node.op_type is OpType.KV_TRANSFER
        ]
        self.assertEqual(len(kv_nodes), 1)
        transfer = kv_nodes[0]
        self.assertEqual(transfer.attributes.get("transfer"), "prefill_to_decode")

        node_by_id = {node.node_id: node for node in self.pd_graph.nodes}
        preds = [edge.src for edge in self.pd_graph.edges if edge.dst == transfer.node_id]
        succs = [edge.dst for edge in self.pd_graph.edges if edge.src == transfer.node_id]
        self.assertTrue(preds and succs, "kv_transfer must sit between two stages")
        self.assertEqual(node_by_id[preds[0]].attributes.get("phase"), "prefill")
        self.assertEqual(node_by_id[succs[0]].attributes.get("phase"), "decode")

    def test_pd_attention_declares_kv_cache(self) -> None:
        """P-D attention / kv_transfer carry a K+V-wide cache, not the QKV width (#75, as #41).

        Mirrors ``test_decoder_attention_declares_kv_cache`` for the P-D graph,
        whose cache length symbol is ``S_prefill`` rather than ``S_ctx``.
        """
        ints = {k: v for k, v in self.pd_graph.symbolic_dims.items() if isinstance(v, int)}
        by_id = {n.node_id: n for n in self.pd_graph.nodes}
        widths = set()
        for nid in ("p_attn", "d_attn"):
            node = by_id[nid]
            a = node.attributes
            with self.subTest(node=nid):
                for key in ("num_q_heads", "num_kv_heads", "head_dim"):
                    self.assertIsInstance(a.get(key), int, key)
                caches = kv_cache_inputs(node)
                self.assertEqual(len(caches), 1)
                cache = caches[0]
                self.assertEqual(cache.shape[:2], ["B", "S_prefill"])
                self.assertEqual(len(cache.shape), 3)
                feature = 2 * a["num_kv_heads"] * a["head_dim"]
                self.assertEqual(evaluate_dimension(cache.shape[2], ints), feature)
                qkv = (a["num_q_heads"] + 2 * a["num_kv_heads"]) * a["head_dim"]
                self.assertEqual(evaluate_dimension(node.inputs[0].shape[1], ints), qkv)
                self.assertNotEqual(feature, qkv)
                widths.add(feature)
                one = node_kv_cache_bytes(node, {**ints, "B": 2, "S_prefill": 1024})
                two = node_kv_cache_bytes(node, {**ints, "B": 2, "S_prefill": 2048})
                self.assertGreater(one, 0.0)
                self.assertEqual(two, 2 * one)
        self.assertEqual(widths, {1024})

        # The kv_transfer payload is exactly the prefill cache (K+V), end to end.
        transfer = by_id["pd_kv_transfer"]
        self.assertEqual(transfer.inputs[0].shape, kv_cache_inputs(by_id["p_attn"])[0].shape)
        self.assertEqual(transfer.outputs[0].shape, kv_cache_inputs(by_id["d_attn"])[0].shape)
        self.assertEqual(evaluate_dimension(transfer.inputs[0].shape[2], ints), 1024)

    def test_pd_graph_is_valid(self) -> None:
        self.assertEqual(self.pd_graph.validate(), [])
        self.assertEqual(self.pd_graph.schema_version, "0.1")
        try:
            import jsonschema  # type: ignore
        except ImportError:  # pragma: no cover - optional dev dependency
            return
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        jsonschema.validate(instance=self.pd_graph.to_dict(), schema=schema)

    def test_all_three_graph_primitives_exercised(self) -> None:
        providers = {"all_reduce": set(), "all_to_all": set(), "kv_transfer": set()}
        for name, graph in self.graphs.items():
            for node in graph.nodes:
                if node.op_type is OpType.COLLECTIVE:
                    kind = node.attributes.get("collective_kind")
                    if kind in providers:
                        providers[kind].add(name)
                elif node.op_type is OpType.KV_TRANSFER:
                    providers["kv_transfer"].add(name)
        for primitive, names in providers.items():
            with self.subTest(primitive=primitive):
                self.assertTrue(names, f"no graph exercises {primitive}")

    # -- deployment schema validation -------------------------------------
    def test_deployments_validate_against_json_schema(self) -> None:
        try:
            import jsonschema  # type: ignore
        except ImportError:  # pragma: no cover - optional dev dependency
            self.skipTest("jsonschema not installed")
        schema = json.loads(DEPLOYMENT_SCHEMA_PATH.read_text(encoding="utf-8"))
        for strategy, deployment in self.deployments.items():
            with self.subTest(strategy=strategy):
                jsonschema.validate(instance=deployment, schema=schema)
                if strategy == "P-D":
                    self.assertEqual(deployment["mode"], "pd_disaggregated")
                    self.assertIn("pd_transfer", deployment["kv_cache"])
                    self.assertTrue({"prefill", "decode"} <= set(deployment["roles"]))
                else:
                    self.assertEqual(deployment["mode"], "colocated")
                    if strategy == "TP":
                        self.assertTrue(
                            any(r["tp"] > 1 for r in deployment["roles"].values())
                        )
                    if strategy == "EP":
                        self.assertTrue(
                            any(r["ep"] > 1 for r in deployment["roles"].values())
                        )

    # -- omission detection guards ----------------------------------------
    def test_omitting_any_strategy_is_detected(self) -> None:
        for strategy in parallelism_matrix.REQUIRED_PARALLELISM_STRATEGIES:
            with self.subTest(omitted=strategy):
                broken = {
                    name: dep
                    for name, dep in self.deployments.items()
                    if name != strategy
                }
                errors = parallelism_matrix.validate_parallelism_matrix(self.graphs, broken)
                self.assertTrue(errors, f"omitting strategy {strategy} was not detected")
                self.assertTrue(any(strategy in err for err in errors), errors)

    def test_omitting_all_reduce_primitive_is_detected(self) -> None:
        broken = {
            name: graph
            for name, graph in self.graphs.items()
            if name != "mini_dense_gqa"
        }
        errors = parallelism_matrix.validate_parallelism_matrix(broken, self.deployments)
        self.assertTrue(any("all_reduce" in err for err in errors), errors)

    def test_omitting_all_to_all_primitive_is_detected(self) -> None:
        broken = {
            name: graph
            for name, graph in self.graphs.items()
            if name not in ("mini_sparse_moe", "mini_mla_sparse")
        }
        errors = parallelism_matrix.validate_parallelism_matrix(broken, self.deployments)
        self.assertTrue(any("all_to_all" in err for err in errors), errors)

    def test_omitting_kv_transfer_primitive_is_detected(self) -> None:
        broken = {
            name: graph
            for name, graph in self.graphs.items()
            if name != "mini_pd_disaggregated"
        }
        errors = parallelism_matrix.validate_parallelism_matrix(broken, self.deployments)
        self.assertTrue(any("kv_transfer" in err for err in errors), errors)


if __name__ == "__main__":
    unittest.main()
