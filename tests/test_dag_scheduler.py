"""Unit tests for the L1 multi-resource DAG scheduler and StepCostOracle (M1-04)."""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixtures import hardware_matrix  # noqa: E402
from passes_support import (  # noqa: E402
    PD_DEPLOYMENT_PATH,
    PRESETS,
    ROOT,
    deployments,
    fixture_graphs,
    single_role_deployment,
    with_preset,
)
from roofsim.cost.roofline import BOUND_TYPES, CostModelConfig  # noqa: E402
from roofsim.engine.dag_scheduler import (  # noqa: E402
    L1StepCostOracle,
    simulate_step,
    stream_of,
)
from roofsim.engine.des_interface import BatchStepState  # noqa: E402
from roofsim.hardware.topology import ClusterTopology  # noqa: E402
from roofsim.ir.simgraph import LayerGroup, OpType, SimEdge, SimGraph, SimNode, TensorMeta  # noqa: E402

B300_CLUSTER = ROOT / "configs" / "hardware" / "cluster_b300_single_node.json"
HETERO_CLUSTER = ROOT / "configs" / "hardware" / "cluster_hetero_pd_b300_h200.json"
BINDINGS = {"M": 64, "B": 4, "S_ctx": 512, "S_new": 16, "S_prefill": 512, "M_vis": 32}


def _t(name, shape, dtype="bf16"):
    return TensorMeta(name=name, shape=list(shape), dtype=dtype)


def _gemm(nid, rows=1024, group=None, stream=None):
    ex = {"stream_id": stream} if stream else {}
    return SimNode(
        nid, OpType.GEMM, inputs=[_t(f"{nid}_x", [rows, 4096])],
        weights=[_t(f"{nid}_w", [4096, 4096])], outputs=[_t(f"{nid}_y", [rows, 4096])],
        layer_group_id=group, execution=ex,
    )


def _bindings_for(graph: SimGraph) -> dict[str, int]:
    """BINDINGS plus any free identifier-free symbol a fixture declares (e.g. typos)."""
    b = dict(BINDINGS)
    for node in graph.nodes:
        for t in node.inputs + node.weights + node.outputs:
            for dim in t.shape:
                if isinstance(dim, str) and dim.isidentifier() and dim not in b \
                        and not isinstance(graph.symbolic_dims.get(dim), int):
                    b[dim] = 8
    return b


def _close(a: float, b: float, rel: float = 1e-9) -> bool:
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-30)


class TestStreamsAndOverlap(unittest.TestCase):
    def setUp(self):
        self.topo = ClusterTopology.load(B300_CLUSTER)
        self.dep = single_role_deployment()

    def _graph(self, s1, s2):
        return SimGraph(graph_id="two", nodes=[_gemm("a", stream=s1), _gemm("b", stream=s2)])

    def test_two_independent_streams_overlap(self):
        same = simulate_step(self._graph("main", "main"), self.topo, self.dep, "worker", "prefill")
        split = simulate_step(self._graph("main", "aux"), self.topo, self.dep, "worker", "prefill")
        t = same.op_results[0].t_layer_ms
        self.assertTrue(_close(same.total_step_ms, 2 * t))
        self.assertTrue(_close(split.total_step_ms, t))  # max, not sum
        tids = {e["tid"] for e in split.trace_events}
        self.assertEqual(tids, {"main", "aux"})

    def test_control_edge_is_precedence(self):
        g = self._graph("main", "aux")
        g.edges.append(SimEdge("a", "b", "control"))
        r = simulate_step(g, self.topo, self.dep, "worker", "prefill")
        self.assertTrue(_close(r.total_step_ms, 2 * r.op_results[0].t_layer_ms))

    def test_async_prefetch_only_gates_consumer(self):
        pre = SimNode("pre", OpType.MEMORY_PREFETCH, inputs=[_t("w", [1 << 20])],
                      outputs=[_t("w_dev", [1 << 20])])
        g = SimGraph(graph_id="p", nodes=[_gemm("a"), pre, _gemm("b")],
                     edges=[SimEdge("a", "b"), SimEdge("pre", "b")])
        self.assertEqual(stream_of(pre), "prefetch")
        r = simulate_step(g, self.topo, self.dep, "worker", "prefill")
        res = {o.node_id: o.t_layer_ms for o in r.op_results}
        self.assertTrue(_close(r.total_step_ms, res["a"] + res["b"]))

    def test_stream_inference(self):
        kv = SimNode("kv", OpType.KV_TRANSFER, attributes={"layerwise_async": True})
        self.assertEqual(stream_of(kv), "kv_transfer")
        kv.attributes["layerwise_async"] = False
        self.assertEqual(stream_of(kv), "main")
        kv.execution["stream_id"] = "copy"
        self.assertEqual(stream_of(kv), "copy")

    def test_trace_events_are_perfetto_complete_events(self):
        g = SimGraph(graph_id="t", layer_groups=[LayerGroup("blk", 3)],
                     nodes=[_gemm("a", group="blk"), _gemm("b", group="blk")],
                     edges=[SimEdge("a", "b")])
        r = simulate_step(g, self.topo, self.dep, "worker", "prefill")
        self.assertEqual(len(r.trace_events), 6)
        json.dumps(r.trace_events)  # serialisable verbatim
        for ev in r.trace_events:
            self.assertEqual(ev["ph"], "X")
            self.assertEqual(ev["pid"], "worker")
            self.assertEqual(ev["tid"], "main")
            for key in ("t_compute_ms", "t_hbm_ms", "t_comm_ms", "t_launch_ms", "bound_type"):
                self.assertIn(key, ev["args"])
        end = max(ev["ts"] + ev["dur"] for ev in r.trace_events)
        self.assertTrue(_close(end, r.total_step_ms * 1e3))
        self.assertEqual(sorted(ev["args"]["layer"] for ev in r.trace_events), [0, 0, 1, 1, 2, 2])


class TestFoldedEqualsExpanded(unittest.TestCase):
    """Acceptance: folded evaluation == scheduling ``expand_layer_groups()``."""

    def _check(self, topo, graph, dep, role, phase, cfg=None):
        b = _bindings_for(graph)
        folded = simulate_step(graph, topo, dep, role, phase, b, cfg)
        ref = simulate_step(graph, topo, dep, role, phase, b, cfg, evaluation="expanded")
        self.assertEqual(ref.evaluation, "expanded")
        self.assertTrue(
            _close(folded.total_step_ms, ref.total_step_ms),
            f"{graph.graph_id}/{role}/{phase}: {folded.total_step_ms} != {ref.total_step_ms}",
        )
        self.assertEqual(len(folded.trace_events), len(ref.trace_events))
        if folded.evaluation == "folded_critical_path":
            key = lambda r: sorted(  # noqa: E731
                (e["args"]["node_id"], e["args"]["layer"], round(e["ts"], 9)) for e in r.trace_events
            )
            self.assertEqual(key(folded), key(ref))
        return folded

    def test_all_fixtures_all_deployments_all_presets(self):
        topo = ClusterTopology.load(B300_CLUSTER)
        modes = set()
        for repeat in (None, 5):
            for name, graph in fixture_graphs().items():
                g = copy.deepcopy(graph)
                if repeat:
                    for lg in g.layer_groups:
                        lg.repeat = repeat
                for dname, dep in deployments().items():
                    for preset in PRESETS:
                        d = with_preset(dep, preset)
                        for role in d["roles"]:
                            for phase in ("prefill", "decode"):
                                with self.subTest(m=name, d=dname, p=preset, r=role, ph=phase, n=repeat):
                                    modes.add(self._check(topo, g, d, role, phase).evaluation)
        # Both folded fast paths and the automatic fallback are exercised.
        self.assertTrue({"folded_critical_path", "folded_serial", "expanded"} <= modes, modes)

    def test_cross_layer_kv_share_edge(self):
        # mini_mla_sparse carries a cross-group enc_mla_attn -> dec_mla_attn edge.
        topo = ClusterTopology.load(B300_CLUSTER)
        g = fixture_graphs()["mini_mla_sparse"]
        for lg in g.layer_groups:
            lg.repeat = 4
        d = single_role_deployment(tp=2, ep=2)
        for phase in ("prefill", "decode"):
            self._check(topo, g, d, "worker", phase)

    def test_multi_stream_contention_falls_back(self):
        topo = ClusterTopology.load(B300_CLUSTER)
        # Two independent branches share "main" while an "aux" stream runs in parallel.
        g = SimGraph(
            graph_id="contend",
            layer_groups=[LayerGroup("blk", 4)],
            nodes=[
                _gemm("src", rows=8, group="blk"),
                _gemm("x", rows=512, group="blk"),
                _gemm("y", rows=2048, group="blk"),
                _gemm("z", rows=1024, group="blk", stream="aux"),
                _gemm("sink", rows=8, group="blk"),
            ],
            edges=[SimEdge("src", d) for d in ("x", "y", "z")]
            + [SimEdge(s, "sink") for s in ("x", "y", "z")],
        )
        r = self._check(topo, g, single_role_deployment(), "worker", "prefill")
        self.assertEqual(r.evaluation, "expanded")


class TestStepResult(unittest.TestCase):
    def setUp(self):
        self.topo = ClusterTopology.load(B300_CLUSTER)

    def test_bound_totals_and_dominant(self):
        g = fixture_graphs()["mini_dense_gqa"]
        d = deployments()["TP"]
        for phase in ("prefill", "decode"):
            r = simulate_step(g, self.topo, d, "worker", phase, BINDINGS)
            totals = {b: 0.0 for b in BOUND_TYPES}
            for o in r.op_results:
                totals[o.bound_type] += o.t_total_ms
                self.assertTrue(_close(o.t_total_ms, o.t_layer_ms * o.repeat))
            self.assertTrue(_close(r.compute_bound_ms, totals["compute"]))
            self.assertTrue(_close(r.hbm_bound_ms, totals["hbm"]))
            self.assertTrue(_close(r.comm_bound_ms, totals["comm"]))
            self.assertEqual(r.launch_bound_ms, totals["launch"])
            self.assertEqual(r.dominant_bottleneck, max(totals, key=lambda k: totals[k]))
            # Single stream: makespan is the sum of all physical-layer op times.
            self.assertTrue(_close(r.total_step_ms, sum(o.t_total_ms for o in r.op_results)))
            self.assertEqual(r.hbm_capacity_gb, 288.0)
            self.assertFalse(r.oom)

    def test_unlowered_graph_divisors_one(self):
        g = SimGraph(graph_id="u", nodes=[_gemm("a")])
        r = simulate_step(g, self.topo, single_role_deployment(), "worker", "prefill", lowered=True)
        self.assertEqual(r.op_results[0].flops, 2 * 1024 * 4096 * 4096)

    def test_tp_divides_gemm_and_adds_all_reduce(self):
        g = fixture_graphs()["mini_dense_gqa"]
        r1 = simulate_step(g, self.topo, single_role_deployment(tp=1), "worker", "prefill", BINDINGS)
        r8 = simulate_step(g, self.topo, single_role_deployment(tp=8), "worker", "prefill", BINDINGS)
        f1 = {o.node_id: o.flops for o in r1.op_results}
        f8 = {o.node_id: o.flops for o in r8.op_results}
        self.assertEqual(f8["dec_qkv_proj"], f1["dec_qkv_proj"] / 8)
        self.assertGreater(r8.comm_bound_ms + sum(o.t_comm_ms for o in r8.op_results), 0.0)

    def test_hbm_capacity_and_oom(self):
        g = SimGraph(graph_id="big", layer_groups=[LayerGroup("blk", 10)],
                     nodes=[SimNode("w", OpType.GEMM, layer_group_id="blk",
                                    inputs=[_t("x", [1, 65536])],
                                    weights=[_t("w", [65536, 65536])],
                                    outputs=[_t("y", [1, 65536])])])
        dep = single_role_deployment()
        r = simulate_step(g, self.topo, dep, "worker", "decode")
        weights = 65536 * 65536 * 2 * 10
        acts = 2 * 65536 * 2
        self.assertTrue(_close(r.hbm_peak_gb, (weights + acts) / 1e9))
        self.assertFalse(r.oom)  # 85.9 GB < 288 GB
        g.layer_groups[0].repeat = 40
        r = simulate_step(g, self.topo, dep, "worker", "decode")
        self.assertTrue(r.oom)  # reported, never raised
        self.assertGreater(r.hbm_peak_gb, r.hbm_capacity_gb)
        # TP shards the weights back under capacity.
        r = simulate_step(g, self.topo, single_role_deployment(tp=8), "worker", "decode")
        self.assertFalse(r.oom)

    def test_kv_cache_from_declared_tensors_and_override(self):
        g = fixture_graphs()["mini_dense_gqa"]
        dep = single_role_deployment()
        r = simulate_step(g, self.topo, dep, "worker", "decode", BINDINGS)
        kv = 4 * 512 * 3072 * 2 * 2  # [B, S_ctx, QKV_DIM] bf16 x 2 layers
        self.assertTrue(_close(r.hbm_breakdown_gb["kv_cache"], kv / 1e9))
        dep["kv_cache"] = {"bytes_per_token_override": 1000.0}
        r = simulate_step(g, self.topo, dep, "worker", "decode", BINDINGS)
        self.assertTrue(_close(r.hbm_breakdown_gb["kv_cache"], 1000.0 * 512 * 4 / 1e9))

    def test_launch_floor_from_deployment(self):
        g = fixture_graphs()["mini_dense_gqa"]
        dep = single_role_deployment()
        dep["fusions"]["enable_launch_floor"] = True
        r = simulate_step(g, self.topo, dep, "worker", "decode", {**BINDINGS, "M": 1, "B": 1})
        self.assertGreater(r.launch_bound_ms, 0.0)
        for o in r.op_results:
            self.assertGreaterEqual(o.t_layer_ms, 4e-3 - 1e-15)


class TestPDDisaggregation(unittest.TestCase):
    def test_kv_transfer_billed_to_prefill_only(self):
        topo = ClusterTopology.load(B300_CLUSTER)
        dep = json.loads(PD_DEPLOYMENT_PATH.read_text())
        g = fixture_graphs()["mini_dense_gqa"]
        pre = simulate_step(g, topo, dep, "prefill", "prefill", BINDINGS)
        dec = simulate_step(g, topo, dep, "decode", "decode", BINDINGS)
        kv_pre = [o for o in pre.op_results if o.op_type == "kv_transfer"]
        self.assertEqual(len(kv_pre), 1)
        self.assertGreater(kv_pre[0].t_comm_ms, 0.0)
        self.assertGreater(kv_pre[0].comm_bytes, 0.0)
        self.assertFalse(any(o.op_type == "kv_transfer" for o in dec.op_results))
        # layerwise_async -> own stream in the trace.
        self.assertIn("kv_transfer", {e["tid"] for e in pre.trace_events})

    def test_hetero_cluster_routes_over_roce_and_uses_decode_chip(self):
        topo = ClusterTopology.load(HETERO_CLUSTER)
        dep = json.loads(PD_DEPLOYMENT_PATH.read_text())
        dep["roles"]["prefill"]["node_bindings"] = ["node-p0:0-3"]
        dep["roles"]["decode"]["node_bindings"] = ["node-d0:0-3"]
        g = fixture_graphs()["mini_sparse_moe"]
        pre = simulate_step(g, topo, dep, "prefill", "prefill", BINDINGS)
        dec = simulate_step(g, topo, dep, "decode", "decode", BINDINGS)
        self.assertEqual(pre.chip_name, "B300")
        self.assertEqual(dec.chip_name, "H200")
        self.assertEqual(dec.hbm_capacity_gb, 141.0)
        kv = next(o for o in pre.op_results if o.op_type == "kv_transfer")
        # RoCE: 2 x 5 us hops, 400/2 GB/s effective.
        expected = (10e-6 + kv.comm_bytes / 200e9) * 1e3
        self.assertTrue(_close(kv.t_comm_ms, expected))
        dequant = [o for o in dec.op_results if o.requires_dequant]
        self.assertTrue(dequant)  # fp4 experts on H200


class TestInvariantMatrix(unittest.TestCase):
    """All fixtures x hardware matrix x TP/EP/P-D: finite, >= 0 and monotone."""

    def test_finite_nonnegative_and_monotone(self):
        chips = hardware_matrix.build_chip_matrix()
        for chip, topo_dict in chips.items():
            topo = ClusterTopology.from_dict(topo_dict)
            for name, g in fixture_graphs().items():
                for dname, dep in deployments().items():
                    for role in dep["roles"]:
                        for phase in ("prefill", "decode"):
                            with self.subTest(chip=chip, m=name, d=dname, r=role, ph=phase):
                                self._check(topo, chip, g, dep, role, phase)

    def _check(self, topo, chip, g, dep, role, phase):
        b = _bindings_for(g)
        base = simulate_step(g, topo, dep, role, phase, b)
        self._finite(base)
        more = simulate_step(g, topo, dep, role, phase, {**b, "M": b["M"] * 4, "M_vis": b["M_vis"] * 4})
        self.assertGreaterEqual(more.total_step_ms, base.total_step_ms * (1 - 1e-12))
        fast = copy.deepcopy(topo)
        prof = fast.chip_profiles[chip]
        prof["compute_pflops"] = {k: v * 2 for k, v in prof["compute_pflops"].items()}
        prof["hbm"]["bandwidth_tbps"] *= 2
        quick = simulate_step(g, fast, dep, role, phase, b)
        self.assertLessEqual(quick.total_step_ms, base.total_step_ms * (1 + 1e-12))
        cal_topo = copy.deepcopy(topo)
        cal_topo.chip_profiles[chip]["efficiency_model"].update(
            default_compute_eff=0.7, default_hbm_eff=0.8
        )
        ideal = simulate_step(g, cal_topo, dep, role, phase, b)
        cal = simulate_step(g, cal_topo, dep, role, phase, b, CostModelConfig(mode="calibrated"))
        self.assertGreaterEqual(cal.total_step_ms, ideal.total_step_ms * (1 - 1e-12))
        self.assertTrue(_close(ideal.total_step_ms, base.total_step_ms))

    def _finite(self, r):
        values = [r.total_step_ms, r.compute_bound_ms, r.hbm_bound_ms, r.comm_bound_ms,
                  r.launch_bound_ms, r.hbm_peak_gb]
        for o in r.op_results:
            values += [o.t_compute_ms, o.t_hbm_ms, o.t_comm_ms, o.t_launch_ms, o.t_total_ms]
        for v in values:
            self.assertTrue(math.isfinite(v) and v >= 0, v)
        self.assertGreater(r.total_step_ms, 0.0)


class TestFusedMatrix(unittest.TestCase):
    def test_fused_supernode_bounds_on_fixtures(self):
        topo = ClusterTopology.load(B300_CLUSTER)
        for name, g in fixture_graphs().items():
            for dname, dep in deployments().items():
                d = with_preset(dep, "sglang_megamoe")
                role = next(iter(d["roles"]))
                r = simulate_step(g, topo, d, role, "prefill", _bindings_for(g))
                for o in r.op_results:
                    if not o.members:
                        continue
                    with self.subTest(m=name, d=dname, n=o.node_id):
                        self.assertLessEqual(o.t_layer_ms, sum(m.t_layer_ms for m in o.members) * (1 + 1e-12))
                        self.assertGreaterEqual(o.t_layer_ms, max(m.t_layer_ms for m in o.members) * (1 - 1e-12))


class TestOracle(unittest.TestCase):
    def test_estimate_step_binds_state(self):
        topo = ClusterTopology.load(B300_CLUSTER)
        g = fixture_graphs()["mini_dense_gqa"]
        oracle = L1StepCostOracle(g, topo, deployments()["TP"])
        dec = oracle.estimate_step("worker", BatchStepState("decode", 1, 1024, 8))
        self.assertEqual(dec.bindings["M"], 8)
        self.assertEqual(dec.bindings["S_ctx"], 1024)
        self.assertEqual(dec.phase, "decode")
        bigger = oracle.estimate_step("worker", BatchStepState("decode", 1, 4096, 8))
        self.assertGreaterEqual(bigger.total_step_ms, dec.total_step_ms)
        pre = oracle.estimate_step("worker", BatchStepState("mixed", 128, 128, 2))
        self.assertEqual(pre.phase, "prefill")
        self.assertEqual(pre.bindings["M"], 256)
        same = simulate_step(g, topo, deployments()["TP"], "worker", "decode", dec.bindings)
        self.assertEqual(same.total_step_ms, dec.total_step_ms)

    def test_unbindable_symbol_errors(self):
        topo = ClusterTopology.load(B300_CLUSTER)
        g = fixture_graphs()["mini_pd"]
        oracle = L1StepCostOracle(g, topo, deployments()["P-D"])
        with self.assertRaises(ValueError):
            oracle.estimate_step("prefill", BatchStepState("prefill", 4, 4, 1))
        oracle = L1StepCostOracle(g, topo, deployments()["P-D"], extra_bindings={"S_prefill": "S_ctx"})
        r = oracle.estimate_step("prefill", BatchStepState("prefill", 4, 64, 1))
        self.assertEqual(r.bindings["S_prefill"], 64)


class TestNoTorch(unittest.TestCase):
    def test_core_imports_without_torch(self):
        code = (
            "import sys; sys.modules['torch'] = None\n"
            "import roofsim.cost, roofsim.cost.roofline, roofsim.cost.calibration\n"
            "import roofsim.engine, roofsim.engine.dag_scheduler, roofsim.engine.des_interface\n"
        )
        env_path = str(ROOT / "src")
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True,
            env={"PYTHONPATH": env_path, "PATH": ""},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
