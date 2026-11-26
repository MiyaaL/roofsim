"""Unit tests for the dual-mode physical Roofline cost model (M1-04)."""

from __future__ import annotations

import copy
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from passes_support import ROOT, single_role_deployment  # noqa: E402
from roofsim.cost.roofline import (  # noqa: E402
    CostModelConfig,
    RooflineCostModel,
    collective_time_s,
    compute_flops,
    get_flops_rule,
    node_activation_bytes,
    register_flops_rule,
)
from roofsim.engine.dag_scheduler import resolve_role_placements  # noqa: E402
from roofsim.hardware.topology import ClusterTopology, FabricRoute  # noqa: E402
from roofsim.ir.simgraph import OpType, SimNode, TensorMeta  # noqa: E402

B300_CLUSTER = ROOT / "configs" / "hardware" / "cluster_b300_single_node.json"
HETERO_CLUSTER = ROOT / "configs" / "hardware" / "cluster_hetero_pd_b300_h200.json"
REL = 1e-6
#: The figures quoted in Issue #4 are printed to 6 significant figures (some
#: truncated, e.g. 37.3111 for 37.311182); compare them at that precision and the
#: exact closed-form expressions at REL.
QUOTED = 1e-5


def assert_rel(case, actual, expected, rel=REL):
    case.assertLessEqual(abs(actual - expected), rel * abs(expected), f"{actual} vs {expected}")


def _t(name, shape, dtype="bf16"):
    return TensorMeta(name=name, shape=list(shape), dtype=dtype)


def gemm(rows=1024, k=4096, n=4096, dtype="bf16", wdtype="bf16", **kw):
    return SimNode(
        node_id=kw.pop("node_id", "gemm"),
        op_type=OpType.GEMM,
        inputs=[_t("x", [rows, k], dtype)],
        weights=[_t("w", [k, n], wdtype)],
        outputs=[_t("y", [rows, n], dtype)],
        compute_dtype=kw.pop("compute_dtype", dtype),
        **kw,
    )


def collective(kind="all_reduce", n_bytes=8_388_608, p=8, **attrs):
    return SimNode(
        node_id=f"{kind}_node",
        op_type=OpType.COLLECTIVE,
        inputs=[_t("payload", [n_bytes // 2], "bf16")],
        outputs=[_t("out", [n_bytes // 2], "bf16")],
        attributes={"collective_kind": kind, "group_size": p, **attrs},
    )


class TestB300ConfigAssumptions(unittest.TestCase):
    """The acceptance numbers are only valid while the config says so."""

    def test_config_values(self):
        topo = ClusterTopology.load(B300_CLUSTER)
        chip = topo.chip_profiles["B300"]
        self.assertEqual(chip["compute_pflops"]["bf16"], 2.5)
        self.assertEqual(chip["hbm"]["bandwidth_tbps"], 8.0)
        fabric = topo.node_profiles["hgx-b300-8gpu"]["intra_node_fabric"]
        self.assertEqual(fabric["unidir_tbps"], 0.9)
        self.assertEqual(fabric["latency_us"], 1.5)
        self.assertEqual(chip["launch_overhead_us"], 4.0)


class TestAcceptanceNumbers(unittest.TestCase):
    def setUp(self):
        self.topo = ClusterTopology.load(B300_CLUSTER)
        self.model = RooflineCostModel(self.topo, "B300")

    def test_1_prefill_gemm_compute_bound(self):
        r = self.model.cost_node(gemm(rows=1024))
        self.assertEqual(r.flops, 34_359_738_368)
        assert_rel(self, r.t_compute_ms, 34_359_738_368 / 2.5e15 * 1e3)
        assert_rel(self, r.t_compute_ms, 0.0137439, QUOTED)
        self.assertEqual(r.hbm_weight_bytes + r.hbm_act_kv_bytes, 33_554_432 + 2 * 8_388_608)
        assert_rel(self, r.t_hbm_ms, (33_554_432 + 2 * 8_388_608) / 8e12 * 1e3)
        assert_rel(self, r.t_hbm_ms, 0.00629146, QUOTED)
        self.assertEqual(r.bound_type, "compute")
        self.assertEqual(r.t_layer_ms, r.t_compute_ms)

    def test_2_decode_gemm_flips_to_hbm(self):
        r = self.model.cost_node(gemm(rows=1))
        assert_rel(self, r.t_compute_ms, 2 * 4096 * 4096 / 2.5e15 * 1e3)
        assert_rel(self, r.t_compute_ms, 1.34218e-5, QUOTED)
        assert_rel(self, r.t_hbm_ms, (33_554_432 + 2 * 8_192) / 8e12 * 1e3)
        assert_rel(self, r.t_hbm_ms, 0.00419635, QUOTED)
        self.assertEqual(r.bound_type, "hbm")

    def test_3_all_reduce_ring_tree_auto(self):
        dep = single_role_deployment(tp=8)
        model = RooflineCostModel(
            self.topo, "B300", role_placements=resolve_role_placements(self.topo, dep), role="worker"
        )
        us = {}
        for alg in ("ring", "tree", "auto"):
            r = model.cost_node(collective(collective_algorithm=alg))
            self.assertEqual(r.comm_bytes, 8_388_608)
            self.assertEqual(r.bound_type, "comm")
            us[alg] = (r.t_comm_ms * 1e3, r.collective_algorithm)
        assert_rel(self, us["ring"][0], 14 * 1.5 + 14 / 8 * 8_388_608 / 9e11 * 1e6)
        assert_rel(self, us["tree"][0], 6 * (1.5 + 8_388_608 / 9e11 * 1e6))
        assert_rel(self, us["ring"][0], 37.3111, QUOTED)
        assert_rel(self, us["tree"][0], 64.9241, QUOTED)
        self.assertEqual(us["auto"], (us["ring"][0], "ring"))
        self.assertEqual(us["tree"][1], "tree")

    def test_4_fp4_on_h200_dequant_to_fp8(self):
        topo = ClusterTopology.load(HETERO_CLUSTER)
        r = RooflineCostModel(topo, "H200").cost_node(
            gemm(rows=4096, wdtype="fp4", compute_dtype="fp4")
        )
        self.assertTrue(r.requires_dequant)
        self.assertEqual(r.effective_compute_dtype, "fp8")
        self.assertAlmostEqual(r.t_compute_ms / (r.flops / 1.979e15 * 1e3), 1.0, delta=1e-12)
        # Weight bytes are billed at the fp4 storage dtype, not the compute dtype.
        self.assertEqual(r.hbm_weight_bytes, 4096 * 4096 * 0.5)
        native = RooflineCostModel(topo, "B300").cost_node(
            gemm(rows=4096, wdtype="fp4", compute_dtype="fp4")
        )
        self.assertFalse(native.requires_dequant)
        self.assertEqual(native.effective_compute_dtype, "fp4")

    def test_5_launch_floor(self):
        node = SimNode(
            node_id="add",
            op_type=OpType.ELEMENTWISE,
            inputs=[_t("a", [16, 1024]), _t("b", [16, 1024])],
            outputs=[_t("c", [16, 1024])],
        )
        off = self.model.cost_node(node)
        self.assertLess(off.t_layer_ms, 4e-3)
        self.assertEqual(off.t_launch_ms, 0.0)
        self.assertEqual(off.bound_type, "hbm")
        on = RooflineCostModel(
            self.topo, "B300", CostModelConfig(enable_launch_floor=True)
        ).cost_node(node)
        self.assertEqual(on.bound_type, "launch")
        self.assertAlmostEqual(on.t_layer_ms, 4e-3, delta=1e-15)


class TestCollectiveFormulas(unittest.TestCase):
    route = FabricRoute(True, "nvlink5", 900.0, 1.5, 1, "nvswitch_full", 1.0)

    def test_kinds(self):
        n, p = 1e6, 4
        a, beta = 1.5e-6, 1e6 / 9e11
        for kind in ("all_gather", "reduce_scatter", "all_to_all"):
            t, _ = collective_time_s(kind, n, p, self.route)
            self.assertAlmostEqual(t, 3 * a + 0.75 * beta, delta=1e-18)
        t, _ = collective_time_s("p2p", n, 2, self.route, count=3)
        self.assertAlmostEqual(t, 3 * (a + beta), delta=1e-18)

    def test_trivial_group(self):
        self.assertEqual(collective_time_s("all_reduce", 1e9, 1, self.route), (0.0, None))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            collective_time_s("broadcastish", 1.0, 2, self.route)
        with self.assertRaises(ValueError):
            collective_time_s("all_reduce", 1.0, 2, self.route, algorithm="hierarchical")

    def test_auto_picks_tree_for_tiny_payload_large_group(self):
        t, alg = collective_time_s("all_reduce", 8.0, 64, self.route)
        self.assertEqual(alg, "tree")
        self.assertLess(t, collective_time_s("all_reduce", 8.0, 64, self.route, "ring")[0])


class TestFlopsRules(unittest.TestCase):
    def test_flops_attribute_wins(self):
        node = gemm(attributes={"flops": "2 * M * 10"})
        self.assertEqual(compute_flops(node, {"M": 3}), 60)
        node.attributes["flops"] = 123.5
        self.assertEqual(compute_flops(node), 123.5)

    def test_memory_bound_ops_numel_output(self):
        for op in (OpType.NORM, OpType.ACTIVATION, OpType.ELEMENTWISE, OpType.EMBEDDING,
                   OpType.SPARSE_INDEXER, OpType.MOE_ROUTER):
            node = SimNode("n", op, inputs=[_t("i", [4, 8])], outputs=[_t("o", [4, 5])])
            self.assertEqual(compute_flops(node), 20, op)

    def test_comm_ops_zero(self):
        for op in (OpType.COLLECTIVE, OpType.KV_TRANSFER, OpType.MEMORY_PREFETCH):
            node = SimNode("n", op, inputs=[_t("i", [4, 8])], outputs=[_t("o", [4, 8])])
            self.assertEqual(compute_flops(node), 0)

    def test_grouped_gemm(self):
        node = SimNode(
            "e", OpType.GROUPED_GEMM,
            inputs=[_t("x", ["M", 64]), _t("idx", ["M", 2], "int32")],
            weights=[_t("w", [8, 64, 128], "fp4")],
            outputs=[_t("y", ["M", 64])],
        )
        self.assertEqual(compute_flops(node, {"M": 10}), 2 * 10 * 8 * 64 * 128)

    def test_attention_rules(self):
        # Decode with a [B, S_ctx, F] KV cache: q rows = B, kv = S_ctx.
        dense = SimNode(
            "a", OpType.ATTENTION,
            inputs=[_t("qkv", ["M", 3072]), _t("kv", ["B", "S_ctx", 3072])],
            outputs=[_t("o", ["M", 2048])],
            attributes={"num_q_heads": 16, "head_dim": 128},
        )
        self.assertEqual(compute_flops(dense, {"M": 4, "B": 4, "S_ctx": 100}), 4 * 4 * 100 * 2048)
        # Self attention over the step's tokens, capped by a sliding window.
        swa = SimNode(
            "s", OpType.ATTENTION, inputs=[_t("x", [64, 2048])], outputs=[_t("o", [64, 2048])],
            attributes={"num_q_heads": 16, "window_size": 16},
        )
        self.assertEqual(compute_flops(swa), 4 * 64 * 16 * 2048)
        # Sparse: kv = top-k from the integer index input; MLA head width.
        mla = SimNode(
            "m", OpType.ATTENTION,
            inputs=[_t("q", [8, 2048]), _t("c", [8, 512]), _t("idx", [8, 32], "int32")],
            outputs=[_t("o", [8, 2048])],
            attributes={"num_q_heads": 16, "kv_lora_rank": 512, "qk_rope_head_dim": 64},
        )
        self.assertEqual(compute_flops(mla), 4 * 8 * 32 * 16 * (512 + 64))
        mla.attributes["kv_len"] = "S"
        self.assertEqual(compute_flops(mla, {"S": 7}), 4 * 8 * 7 * 16 * 576)

    def test_register_custom_rule(self):
        previous = get_flops_rule("custom")
        try:
            register_flops_rule("custom", lambda node, b: 42.0)
            self.assertEqual(compute_flops(SimNode("c", OpType.CUSTOM)), 42.0)
            with self.assertRaises(ValueError):
                register_flops_rule("custom", lambda n, b: 0.0, overwrite=False)
        finally:
            register_flops_rule("custom", previous)


class TestShardingAndContention(unittest.TestCase):
    def setUp(self):
        self.topo = ClusterTopology.load(B300_CLUSTER)

    def test_per_rank_divisors(self):
        model = RooflineCostModel(self.topo, "B300")
        base = model.cost_node(gemm())
        node = gemm()
        node.execution["sharding"] = {"per_rank": {"weights": 4, "compute": 8, "activations": 2}}
        r = model.cost_node(node, repeat=3)
        self.assertEqual(r.flops, base.flops / 8)
        self.assertEqual(r.hbm_weight_bytes, base.hbm_weight_bytes / 4)
        self.assertEqual(r.hbm_act_kv_bytes, base.hbm_act_kv_bytes / 2)
        self.assertEqual(r.t_total_ms, r.t_layer_ms * 3)
        self.assertEqual(r.repeat, 3)

    def test_comm_sm_contention(self):
        node = gemm()
        node.execution["comm_sm_fraction"] = 0.25
        off = RooflineCostModel(self.topo, "B300").cost_node(node)
        on = RooflineCostModel(
            self.topo, "B300", CostModelConfig(enable_comm_sm_contention=True)
        ).cost_node(node)
        self.assertAlmostEqual(on.t_compute_ms, off.t_compute_ms / 0.75, delta=1e-15)
        self.assertEqual(on.t_hbm_ms, off.t_hbm_ms)
        self.assertEqual(on.comm_sm_fraction, 0.25)

    def test_collective_without_placements_errors(self):
        with self.assertRaises(ValueError):
            RooflineCostModel(self.topo, "B300").cost_node(collective())

    def test_unbound_symbol_is_reported(self):
        with self.assertRaisesRegex(ValueError, "gemm"):
            RooflineCostModel(self.topo, "B300").cost_node(gemm(rows="M"))

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            CostModelConfig(mode="magic")
        cfg = CostModelConfig.from_deployment(
            {"fusions": {"enable_launch_floor": True, "enable_comm_sm_contention": True}}
        )
        self.assertTrue(cfg.enable_launch_floor and cfg.enable_comm_sm_contention)


def _fused(members, kind="compute_hbm"):
    return SimNode(
        node_id="fused",
        op_type=OpType.FUSED_SUPERNODE,
        attributes={"fusion_kind": kind, "members": [m.to_dict() for m in members]},
    )


class TestFusedSupernode(unittest.TestCase):
    def setUp(self):
        self.topo = ClusterTopology.load(B300_CLUSTER)
        dep = single_role_deployment(tp=8)
        self.placements = resolve_role_placements(self.topo, dep)

    def _model(self, **cfg):
        return RooflineCostModel(
            self.topo, "B300", CostModelConfig(**cfg), role_placements=self.placements, role="worker"
        )

    def _members(self):
        g = gemm(rows=256, node_id="g")
        add = SimNode("add", OpType.ELEMENTWISE, inputs=[_t("y", [256, 4096])],
                      outputs=[_t("z", [256, 4096])])
        ar = collective(n_bytes=256 * 4096 * 2)
        ar.node_id = "ar"
        return [g, add, ar]

    def test_sum_and_max_semantics(self):
        for launch in (False, True):
            model = self._model(enable_launch_floor=launch)
            members = self._members()
            fused = model.cost_node(_fused(members, "comm_compute"))
            singles = [model.cost_node(m) for m in members]
            for attr in ("t_compute_ms", "t_comm_ms"):
                self.assertAlmostEqual(
                    getattr(fused, attr), sum(getattr(s, attr) for s in singles), delta=1e-15
                )
            # HBM: the gemm output ``y`` is consumed by ``add`` inside the group, so it
            # is billed neither as the gemm output nor as the add input.
            boundary = 4096 * 4096 * 2 + (256 * 4096 * 2) * 4  # w + x, z, payload, out
            assert_rel(self, fused.hbm_weight_bytes + fused.hbm_act_kv_bytes, boundary)
            assert_rel(self, fused.t_hbm_ms, boundary / 8e12 * 1e3)
            self.assertLess(fused.t_hbm_ms, sum(s.t_hbm_ms for s in singles))
            self.assertAlmostEqual(fused.t_hbm_ms, sum(m.t_hbm_ms for m in fused.members), delta=1e-15)
            self.assertEqual(fused.t_launch_ms, singles[0].t_launch_ms)  # counted once
            self.assertLessEqual(fused.t_layer_ms, sum(s.t_layer_ms for s in singles) + 1e-15)
            self.assertGreaterEqual(fused.t_layer_ms, max(m.t_layer_ms for m in fused.members) - 1e-15)
            self.assertEqual(len(fused.members), 3)
            self.assertEqual(fused.flops, sum(s.flops for s in singles))

    def test_prefetch_counts_hbm_only(self):
        model = self._model()
        fused = model.cost_node(_fused(self._members(), "prefetch"))
        self.assertEqual(fused.t_compute_ms, 0.0)
        self.assertEqual(fused.t_comm_ms, 0.0)
        self.assertEqual(fused.bound_type, "hbm")

    def test_member_level_sharding_preferred(self):
        g = gemm(node_id="g")
        g.execution["sharding"] = {"per_rank": {"weights": 2, "compute": 2, "activations": 2}}
        node = _fused([g])
        node.execution["sharding"] = {"per_rank": {"weights": 8, "compute": 8, "activations": 8}}
        r = self._model().cost_node(node)
        self.assertEqual(r.flops, 34_359_738_368 / 2)


class TestFusedBoundaryBytes(unittest.TestCase):
    """Regression for #4 review: intra-fusion intermediates must not hit HBM."""

    EXPECTED_BYTES = 64 * 128 * 2 + 4 * 64 * 2 + 4 * 128 * 2  # w + x + z = 17,920
    EXPECTED_T_HBM_MS = 17_920 / 8e12 * 1e3  # 2.176e-6 ms

    def setUp(self):
        self.model = RooflineCostModel(ClusterTopology.load(B300_CLUSTER), "B300", CostModelConfig())

    def _chain(self):
        norm = SimNode("norm", OpType.NORM, inputs=[_t("x", [4, 64])], outputs=[_t("y", [4, 64])])
        mm = SimNode(
            "mm",
            OpType.GEMM,
            inputs=[_t("y", [4, 64])],
            weights=[_t("w", [64, 128])],
            outputs=[_t("z", [4, 128])],
        )
        return norm, mm

    def _check(self, node):
        r = self.model.cost_node(node)
        self.assertEqual(r.hbm_weight_bytes, 64 * 128 * 2)
        self.assertEqual(r.hbm_weight_bytes + r.hbm_act_kv_bytes, self.EXPECTED_BYTES)
        assert_rel(self, r.t_hbm_ms, self.EXPECTED_T_HBM_MS)
        self.assertEqual(node_activation_bytes(node, {}), 4 * 64 * 2 + 4 * 128 * 2)
        self.assertEqual(r.bound_type, "hbm")
        self.assertEqual(r.t_layer_ms, r.t_hbm_ms)
        return r

    def test_hand_built_producer_consumer_chain(self):
        r = self._check(_fused(list(self._chain())))
        self.assertEqual(len(r.members), 2)

    def test_nested_fusion(self):
        norm, mm = self._chain()
        inner = _fused([norm])
        inner.node_id = "inner"
        r = self._check(_fused([inner, mm]))
        self.assertEqual([m.node_id for m in r.members], ["norm", "mm"])
        inner2 = _fused([norm, mm])
        inner2.node_id = "inner2"
        self._check(_fused([inner2]))

    def test_fuse_group_epilogue(self):
        from roofsim.ir.simgraph import SimEdge, SimGraph
        from roofsim.passes.fusion import fuse_group

        mm = gemm(rows=256, node_id="mm")  # x -> y
        act = SimNode("act", OpType.ACTIVATION, inputs=[_t("y", [256, 4096])],
                      outputs=[_t("a", [256, 4096])])
        add = SimNode("add", OpType.ELEMENTWISE, inputs=[_t("a", [256, 4096]), _t("res", [256, 4096])],
                      outputs=[_t("o", [256, 4096])])
        g = SimGraph(
            graph_id="epi",
            nodes=[mm, act, add],
            edges=[SimEdge("mm", "act", tensor_name="y"), SimEdge("act", "add", tensor_name="a")],
        )
        fused = fuse_group(g, "epi_grp", ["mm", "act", "add"]).nodes[0]
        self.assertEqual([t.name for t in fused.inputs], ["x", "res"])
        self.assertEqual([t.name for t in fused.outputs], ["o"])
        r = self.model.cost_node(fused)
        act_bytes = 256 * 4096 * 2 * 3  # x, res, o
        self.assertEqual(r.hbm_act_kv_bytes, act_bytes)
        self.assertEqual(node_activation_bytes(fused, {}), act_bytes)
        assert_rel(self, r.t_hbm_ms, (4096 * 4096 * 2 + act_bytes) / 8e12 * 1e3)

    def test_declared_outputs_respected(self):
        """An intermediate that also escapes the group (declared output) is billed once."""
        norm, mm = self._chain()
        node = _fused([norm, mm])
        node.outputs = [_t("y", [4, 64]), _t("z", [4, 128])]
        r = self.model.cost_node(node)
        self.assertEqual(r.hbm_act_kv_bytes, 4 * 64 * 2 * 2 + 4 * 128 * 2)

    def test_per_member_activation_sharding(self):
        norm, mm = self._chain()
        mm.execution["sharding"] = {"per_rank": {"weights": 2, "compute": 2, "activations": 2}}
        r = self.model.cost_node(_fused([norm, mm]))
        self.assertEqual(r.hbm_weight_bytes, 64 * 128 * 2 / 2)
        self.assertEqual(r.hbm_act_kv_bytes, 4 * 64 * 2 + 4 * 128 * 2 / 2)


class TestCalibratedMode(unittest.TestCase):
    def _topo(self, **eff):
        topo = ClusterTopology.load(B300_CLUSTER)
        topo.chip_profiles = copy.deepcopy(topo.chip_profiles)
        topo.chip_profiles["B300"]["efficiency_model"].update(eff)
        return topo

    def test_ideal_ignores_profile(self):
        topo = self._topo(default_compute_eff=0.5, default_hbm_eff=0.5)
        r = RooflineCostModel(topo, "B300").cost_node(gemm())
        self.assertEqual((r.eta_compute, r.eta_hbm), (1.0, 1.0))
        self.assertTrue(all(v == 0.0 for v in r.gap_breakdown.values()))

    def test_default_efficiencies_and_gap(self):
        topo = self._topo(default_compute_eff=0.8, default_hbm_eff=0.5)
        ideal = RooflineCostModel(topo, "B300").cost_node(gemm())
        cal = RooflineCostModel(topo, "B300", CostModelConfig(mode="calibrated")).cost_node(gemm())
        self.assertAlmostEqual(cal.t_compute_ms, ideal.t_compute_ms / 0.8, delta=1e-15)
        self.assertAlmostEqual(cal.t_hbm_ms, ideal.t_hbm_ms / 0.5, delta=1e-15)
        self.assertAlmostEqual(cal.gap_breakdown["compute"], cal.t_compute_ms - ideal.t_compute_ms)
        self.assertAlmostEqual(cal.gap_breakdown["hbm"], cal.t_hbm_ms - ideal.t_hbm_ms)
        self.assertAlmostEqual(cal.gap_breakdown["op"], cal.t_layer_ms - ideal.t_layer_ms)
        self.assertGreaterEqual(cal.t_layer_ms, ideal.t_layer_ms)

    def test_mnk_table_nearest_bucket(self):
        table = {"entries": [
            {"m": 1, "n": 4096, "k": 4096, "compute_eff": 0.1, "hbm_eff": 0.9},
            {"m": 1024, "n": 4096, "k": 4096, "compute_eff": 0.7},
        ]}
        topo = self._topo(default_hbm_eff=0.6, calibration_profile="unit_table")
        cfg = CostModelConfig(mode="calibrated", calibration_profiles={"unit_table": table})
        model = RooflineCostModel(topo, "B300", cfg)
        big = model.cost_node(gemm(rows=2000))
        self.assertEqual((big.eta_compute, big.eta_hbm), (0.7, 0.6))
        small = model.cost_node(gemm(rows=2))
        self.assertEqual((small.eta_compute, small.eta_hbm), (0.1, 0.9))
        # Non-GEMM ops use chip defaults.
        add = SimNode("a", OpType.ELEMENTWISE, inputs=[_t("x", [4, 4])], outputs=[_t("y", [4, 4])])
        self.assertEqual(model.cost_node(add).eta_hbm, 0.6)

    def test_invalid_profile_raises(self):
        topo = self._topo(calibration_profile="/nonexistent/table.json")
        with self.assertRaises(ValueError):
            RooflineCostModel(topo, "B300", CostModelConfig(mode="calibrated")).cost_node(gemm())


class TestMonotonicity(unittest.TestCase):
    def test_rows_and_hardware(self):
        topo = ClusterTopology.load(B300_CLUSTER)
        prev = 0.0
        for rows in (1, 2, 16, 128, 1024, 8192):
            t = RooflineCostModel(topo, "B300").cost_node(gemm(rows=rows)).t_layer_ms
            self.assertGreaterEqual(t, prev)
            prev = t
        for rows in (1, 8192):
            base = RooflineCostModel(topo, "B300").cost_node(gemm(rows=rows)).t_layer_ms
            for key, path in (("compute_pflops", "bf16"), ("hbm", "bandwidth_tbps")):
                faster = copy.deepcopy(topo)
                faster.chip_profiles["B300"][key][path] *= 2
                t = RooflineCostModel(faster, "B300").cost_node(gemm(rows=rows)).t_layer_ms
                self.assertLessEqual(t, base)
                self.assertTrue(math.isfinite(t) and t >= 0)


if __name__ == "__main__":
    unittest.main()
