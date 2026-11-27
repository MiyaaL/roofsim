"""Simulation-level invariant matrix: parallelism, fusion, topology, phase gating (#33).

Invariants 5 (parallelism), 6 (fusion) and 8 (topology) over the matrix of
``tests/fixtures/invariant_matrix.py``, plus phase gating through
``LayerGroup.active_in_phases`` (#37).  Pure standard library.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "src"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fixtures import invariant_matrix as im  # noqa: E402
from fixtures import parallelism_matrix as pm  # noqa: E402
from passes_support import PRESETS, deployments, with_preset  # noqa: E402
from roofsim.hardware.topology import ClusterTopology  # noqa: E402
from roofsim.ir.simgraph import OpType, SimGraph  # noqa: E402
from roofsim.passes import lower_graph  # noqa: E402
from roofsim.passes.sharding import SHARDING_RULES  # noqa: E402

REL = 1e-9
MULTINODE_ROCE = ROOT / "configs" / "hardware" / "cluster_multinode_roce.json"
HETERO_PD = ROOT / "configs" / "hardware" / "cluster_hetero_pd_b300_h200.json"
DEGREES = (1, 2, 4, 8)


def _le(a: float, b: float, rel: float = REL) -> bool:
    return a <= b * (1 + rel) + 1e-15


def _close(a: float, b: float, rel: float = REL) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=1e-15)


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


#: Op classes whose weights *and* compute are divided by ``tp`` (from the pass's own table).
TP_SHARDED_OPS = frozenset(op for op, (w, c, _a) in SHARDING_RULES.items() if w == ("tp",) and "tp" in c)
EXPERT_OPS = frozenset(op for op, (w, _c, _a) in SHARDING_RULES.items() if w == ("expert",))


# --------------------------------------------------------------------------- #
# Invariant 5: parallelism                                                    #
# --------------------------------------------------------------------------- #
class TestParallelismInvariants(unittest.TestCase):
    def test_tp8_divides_sharded_weights_and_compute_by_eight_and_adds_comm(self) -> None:
        """Megatron TP splits column/row-parallel weights and their FLOPs evenly over ``tp`` ranks.

        The partial sums must be all-reduced, so comm time appears.
        """
        self.assertTrue({"gemm", "attention", "lm_head"} <= TP_SHARDED_OPS)
        self.assertIn(OpType.GROUPED_GEMM.value, EXPERT_OPS)
        for model, chip, phase in itertools.product(im.MODELS, im.CHIPS, im.PHASES):
            tp1 = im.ops_by_id(im.simulate_cell(model, chip, "colocated_tp1", phase))
            r8 = im.simulate_cell(model, chip, "TP", phase)
            with self.subTest(model=model, chip=chip, phase=phase):
                sharded = [op for op in r8.op_results if op.op_type in TP_SHARDED_OPS]
                self.assertTrue(sharded)
                for op in sharded:
                    ref = tp1[op.node_id]
                    self.assertTrue(_close(op.flops * 8, ref.flops), op.node_id)
                    self.assertTrue(_close(op.hbm_weight_bytes * 8, ref.hbm_weight_bytes), op.node_id)
                reduces = [op for op in r8.op_results if op.op_type == "collective" and op.t_comm_ms > 0]
                self.assertTrue(reduces)
                self.assertGreater(im.total(r8, "t_comm_ms"), 0.0)

    def test_ep_divides_expert_weights_and_adds_all_to_all_growing_with_payload(self) -> None:
        """EP=8 places 1/8 of the experts per rank; tokens are dispatched/combined by all_to_all.

        That comm cost grows with the routed payload.
        """
        for model, chip in itertools.product(sorted(im.MOE_MODELS), im.CHIPS):
            tp1 = im.simulate_cell(model, chip, "colocated_tp1", "prefill")
            ep = im.simulate_cell(model, chip, "EP", "prefill")
            with self.subTest(model=model, chip=chip, check="expert sharding"):
                ref = im.ops_by_id(tp1)
                experts = [op for op in ep.op_results if op.op_type in EXPERT_OPS]
                self.assertTrue(experts)
                for op in experts:
                    self.assertTrue(_close(op.hbm_weight_bytes * 8, ref[op.node_id].hbm_weight_bytes))
                    self.assertTrue(_close(op.flops * 8, ref[op.node_id].flops))
                self.assertEqual(im.total(tp1, "t_comm_ms"), 0.0)
            for phase, axis in (("prefill", "S_new"), ("decode", "B")):
                a2a_time, a2a_bytes = [], []
                for f in (1, 4, 16):
                    point = dict(im.WORKLOAD_POINTS[phase])
                    point[axis] *= f
                    point["S_ctx"] = max(point["S_ctx"], point["S_new"])
                    r = im.simulate_cell(model, chip, "EP", phase, **point)
                    a2a = [op for op in r.op_results if op.op_type == "collective"]
                    a2a_time.append(sum(op.t_comm_ms * op.repeat for op in a2a))
                    a2a_bytes.append(sum(op.comm_bytes * op.repeat for op in a2a))
                with self.subTest(model=model, chip=chip, phase=phase, grows_with=axis):
                    self.assertGreater(a2a_time[0], 0.0)
                    self.assertEqual(a2a_time, sorted(set(a2a_time)))  # strictly increasing
                    self.assertEqual(a2a_bytes, sorted(set(a2a_bytes)))

    def test_degree_one_everywhere_means_zero_comm(self) -> None:
        """With every parallel degree 1 there is no peer to talk to: comm time is exactly 0."""
        for model, chip, phase in itertools.product(im.MODELS, im.CHIPS, im.PHASES):
            for preset in im.PRESETS:
                r = im.simulate_cell(model, chip, "colocated_tp1", phase, preset=preset)
                with self.subTest(model=model, chip=chip, phase=phase, preset=preset):
                    self.assertEqual(r.comm_bound_ms, 0.0)
                    self.assertEqual([op.node_id for op in im.iter_ops(r.op_results) if op.t_comm_ms != 0.0], [])

    def test_pd_prefill_role_bills_the_kv_transfer(self) -> None:
        """P-D disaggregation ships the prefill KV cache to the decode pool.

        The prefill role pays for it: alpha plus a non-zero payload equal to the
        KV cache the decode pool then holds (every fixture declares one, #38).
        The payload never exceeds the prefill role's own KV footprint, which may
        be larger: ``mini_mla_sparse`` ships only the prefill-only encoder cache
        that its decoder reuses through the ``kv_share`` edge.
        """
        for model in im.MODELS:
            self.assertTrue(im.declares_kv_cache(im.graph(model)), model)
        for model, chip in itertools.product(im.MODELS, im.CHIPS):
            for preset in im.PRESETS:
                r = im.simulate_cell(model, chip, "P-D", "prefill", preset=preset)
                same = {k: r.bindings[k] for k in ("B", "S_ctx")}  # same sequences, decode side
                dec = im.simulate_cell(model, chip, "P-D", "decode", preset=preset, **same)
                kv = [op for op in im.iter_ops(r.op_results) if op.op_type == "kv_transfer"]
                with self.subTest(model=model, chip=chip, preset=preset):
                    self.assertEqual(len(kv), 1)
                    self.assertGreater(kv[0].t_comm_ms, 0.0)
                    self.assertGreater(kv[0].comm_bytes, 0.0)
                    self.assertTrue(_close(kv[0].comm_bytes, dec.hbm_breakdown_gb["kv_cache"] * 1e9))
                    self.assertTrue(_le(kv[0].comm_bytes, r.hbm_breakdown_gb["kv_cache"] * 1e9))

    def test_pd_decode_role_excludes_prefill_only_work(self) -> None:
        """The decode pool never runs prefill-only layer groups, never re-bills the KV hand-off.

        It also never holds prefill-only weights.
        """
        live = 0
        for model, chip in itertools.product(im.MODELS, im.CHIPS):
            g = im.graph(model)
            prefill_only = im.prefill_only_groups(g)
            for preset in im.PRESETS:
                dec = im.simulate_cell(model, chip, "P-D", "decode", preset=preset)
                pre = im.simulate_cell(model, chip, "P-D", "prefill", preset=preset)
                with self.subTest(model=model, chip=chip, preset=preset):
                    ops = list(im.iter_ops(dec.op_results))
                    self.assertEqual([o.node_id for o in ops if o.layer_group_id in prefill_only], [])
                    self.assertEqual([o.node_id for o in ops if o.op_type == "kv_transfer"], [])
                    if prefill_only:
                        live += 1
                        self.assertLess(dec.hbm_breakdown_gb["weights"], pre.hbm_breakdown_gb["weights"])
                    else:
                        self.assertTrue(_close(dec.hbm_breakdown_gb["weights"], pre.hbm_breakdown_gb["weights"]))
        self.assertGreater(live, 0, "no fixture has a prefill-only layer group")

    def test_hbm_peak_per_rank_non_increasing_in_tp_and_ep(self) -> None:
        """Adding ranks along TP or EP only ever spreads per-rank weights/KV/activations thinner."""
        for model, chip, phase in itertools.product(im.MODELS, im.CHIPS, im.PHASES):
            for axis in ("tp", "ep"):
                peaks = []
                for d in DEGREES:
                    dep = im.colocated_deployment(**{axis: d})
                    peaks.append(im.simulate_cell(model, chip, "colocated_tp1", phase, deployment=dep).hbm_peak_gb)
                with self.subTest(model=model, chip=chip, phase=phase, axis=axis):
                    for a, b in itertools.pairwise(peaks):
                        self.assertTrue(_le(b, a), peaks)
                    if axis == "tp" or model in im.MOE_MODELS:
                        self.assertLess(peaks[-1], peaks[0])


# --------------------------------------------------------------------------- #
# Invariant 6: fusion                                                         #
# --------------------------------------------------------------------------- #
FUSION_STRATEGIES = ("TP", "EP", "P-D", "colocated_tp1")


class TestFusionInvariants(unittest.TestCase):
    def test_megamoe_never_slower_than_deepep_unfused_and_identical_on_dense(self) -> None:
        """The MoE megakernel only removes HBM round-trips/launches of the unfused DeepEP path.

        A model without experts has nothing to fuse.
        """
        faster = 0
        for model, chip, strategy, phase in im.cells():
            mega = im.simulate_cell(model, chip, strategy, phase, preset="sglang_megamoe")
            unfused = im.simulate_cell(model, chip, strategy, phase, preset="deepep_unfused")
            with self.subTest(model=model, chip=chip, strategy=strategy, phase=phase):
                if model in im.DENSE_MODELS:
                    self.assertEqual(mega.total_step_ms, unfused.total_step_ms)
                else:
                    self.assertTrue(_le(mega.total_step_ms, unfused.total_step_ms))
                    faster += mega.total_step_ms < unfused.total_step_ms * (1 - 1e-6)
        self.assertGreater(faster, 0, "megamoe never helped: fusion invariant is vacuous")

    def test_fused_supernode_time_between_max_member_and_sum_of_members(self) -> None:
        """Overlap inside a megakernel: it can't beat its slowest member nor exceed serial members."""
        seen = 0
        for model, chip, strategy, phase in im.cells():
            for preset in im.PRESETS:
                r = im.simulate_cell(model, chip, strategy, phase, preset=preset)
                for op in im.iter_ops(r.op_results):
                    if not op.members:
                        continue
                    seen += 1
                    t = [m.t_layer_ms for m in op.members]
                    with self.subTest(model=model, chip=chip, strategy=strategy, phase=phase,
                                      preset=preset, node=op.node_id):
                        self.assertTrue(_le(max(t), op.t_layer_ms), (max(t), op.t_layer_ms))
                        self.assertTrue(_le(op.t_layer_ms, sum(t)), (op.t_layer_ms, sum(t)))
        self.assertGreater(seen, 0)

    def test_weight_bytes_conserved_across_presets(self) -> None:
        """Fusion regroups ops; it never adds or drops a weight byte."""
        for model, chip, strategy, phase in im.cells():
            weights, streamed = [], []
            for preset in im.PRESETS:
                r = im.simulate_cell(model, chip, strategy, phase, preset=preset)
                weights.append(r.hbm_breakdown_gb["weights"])
                streamed.append(im.total(r, "hbm_weight_bytes"))
            with self.subTest(model=model, chip=chip, strategy=strategy, phase=phase):
                for w in weights[1:]:
                    self.assertTrue(_close(w, weights[0]), weights)
                for s in streamed[1:]:
                    self.assertTrue(_close(s, streamed[0]), streamed)


# --------------------------------------------------------------------------- #
# Invariant 8: topology                                                       #
# --------------------------------------------------------------------------- #
#: Rank groups on ``cluster_multinode_roce.json``: one NVLink node, two nodes on
#: the direct IB link, two nodes only reachable through the RoCE switch.
ROUTES = {"nvlink": ["node-0:0-7"], "ib": ["node-0:0-3", "node-1:0-3"], "roce": ["node-0:0-3", "node-2:0-3"]}


def _bound(dep: dict, bindings: list[str]) -> dict:
    dep = copy.deepcopy(dep)
    dep["roles"]["worker"]["node_bindings"] = list(bindings)
    return dep


class TestTopologyInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.roce = _load(MULTINODE_ROCE)
        cls.hetero = _load(HETERO_PD)
        cls.topo = ClusterTopology.from_dict(cls.roce)
        cls.topo_oversub = ClusterTopology.from_dict(im.scale_oversubscription(copy.deepcopy(cls.roce), 2.0))
        cls.chip = next(iter(cls.roce["chip_profiles"]))

    def _run(self, model: str, phase: str, axis: str, route: str, topo: ClusterTopology):
        dep = _bound(im.colocated_deployment(**{axis: 8}), ROUTES[route])
        return im.simulate_cell(model, self.chip, "colocated_tp1", phase, topology=topo, deployment=dep)

    def test_intra_node_collective_never_slower_than_inter_node(self) -> None:
        """For equal payload, NVLink beats IB and RoCE on both bandwidth and alpha."""
        seen = 0
        for model, phase, axis in itertools.product(im.MODELS, im.PHASES, ("tp", "ep")):
            runs = {route: self._run(model, phase, axis, route, self.topo) for route in ROUTES}
            by_route = {k: im.ops_by_id(v) for k, v in runs.items()}
            for node_id, op in by_route["nvlink"].items():
                if op.op_type != "collective" or op.comm_bytes == 0:
                    continue
                seen += 1
                for inter in ("ib", "roce"):
                    other = by_route[inter][node_id]
                    with self.subTest(model=model, phase=phase, axis=axis, node=node_id, vs=inter):
                        self.assertEqual(op.comm_bytes, other.comm_bytes)
                        self.assertTrue(_le(op.t_comm_ms, other.t_comm_ms))
            with self.subTest(model=model, phase=phase, axis=axis, scope="step"):
                for inter in ("ib", "roce"):
                    self.assertTrue(_le(runs["nvlink"].total_step_ms, runs[inter].total_step_ms))
        self.assertGreater(seen, 0)

    def test_oversubscription_x2_never_speeds_anything_up(self) -> None:
        """Oversubscription divides effective link bandwidth.

        Doubling it can only lengthen ops, and it strictly slows the RoCE-routed collectives.
        """
        for model, phase, axis in itertools.product(im.MODELS, im.PHASES, ("tp", "ep")):
            for route in ROUTES:
                base = self._run(model, phase, axis, route, self.topo)
                over = self._run(model, phase, axis, route, self.topo_oversub)
                with self.subTest(model=model, phase=phase, axis=axis, route=route):
                    self.assertTrue(_le(base.total_step_ms, over.total_step_ms))
                    for a, b in zip(base.op_results, over.op_results, strict=True):
                        self.assertTrue(_le(a.t_layer_ms, b.t_layer_ms), a.node_id)
                    comm_a, comm_b = im.total(base, "t_comm_ms"), im.total(over, "t_comm_ms")
                    if route == "roce" and comm_a > 0:
                        self.assertGreater(comm_b, comm_a)
                    if route == "nvlink":
                        self.assertEqual(comm_a, comm_b)  # intra-node never touches the links

    def test_hetero_pd_inter_node_kv_transfer_not_faster_than_intra_node(self) -> None:
        """Hetero P-D ships the same KV payload over RoCE instead of NVLink.

        Prefill on B300 in both cases; never faster, and oversubscription only slows it.
        """
        pd = pm.build_pd_deployment()
        hetero_dep = copy.deepcopy(pd)
        hetero_dep["roles"]["prefill"]["node_bindings"] = ["node-p0:0-1"]
        hetero_dep["roles"]["decode"]["node_bindings"] = ["node-d0:0-1"]
        # Cross-node pools cannot use an NVLink-pinned transfer; let the router pick RoCE.
        hetero_dep["kv_cache"]["pd_transfer"]["fabric"] = "auto"
        hetero = ClusterTopology.from_dict(self.hetero)
        hetero_over = ClusterTopology.from_dict(im.scale_oversubscription(copy.deepcopy(self.hetero), 2.0))
        prefill_chip = self.hetero["node_profiles"]["hgx-b300-8gpu"]["chip"]
        for model, preset in itertools.product(im.MODELS, ("none", "sglang_megamoe")):
            dep = copy.deepcopy(hetero_dep)
            dep["fusions"]["preset"] = preset
            intra = im.simulate_cell(model, prefill_chip, "P-D", "prefill", preset=preset)
            inter = im.simulate_cell(model, prefill_chip, "P-D", "prefill", topology=hetero, deployment=dep)
            over = im.simulate_cell(model, prefill_chip, "P-D", "prefill", topology=hetero_over, deployment=dep)
            kv = [
                next(op for op in im.iter_ops(r.op_results) if op.op_type == "kv_transfer")
                for r in (intra, inter, over)
            ]
            with self.subTest(model=model, preset=preset):
                self.assertEqual(inter.chip_name, intra.chip_name)
                self.assertEqual(kv[0].comm_bytes, kv[1].comm_bytes)
                self.assertTrue(_le(kv[0].t_comm_ms, kv[1].t_comm_ms))
                self.assertTrue(_le(kv[1].t_comm_ms, kv[2].t_comm_ms))
                self.assertTrue(_le(intra.total_step_ms, inter.total_step_ms))
                if kv[1].comm_bytes > 0:
                    self.assertGreater(kv[2].t_comm_ms, kv[1].t_comm_ms)
            dec = im.simulate_cell(model, prefill_chip, "P-D", "decode", topology=hetero, deployment=dep)
            with self.subTest(model=model, preset=preset, role="decode"):
                self.assertNotEqual(dec.chip_name, inter.chip_name)  # heterogeneous pools really differ


# --------------------------------------------------------------------------- #
# Phase gating (P-D / decode step composition)                                #
# --------------------------------------------------------------------------- #
#: The VLM vision prefix / suffix that sit in ``repeat=1`` prefill-only phase blocks (#37).
VLM_PHASE_BLOCK_NODES = ("vit_patch_embed", "aligner_proj", "aligner_norm")
#: ``mini_vlm`` decode bindings: a decode step carries no new image.
VLM_DECODE_EXTRA = {"M_vis": 0}


def _billed(result) -> set[str]:
    return {o.node_id for o in im.iter_ops(result.op_results)}


def _member_ids(nodes) -> set[str]:
    """Node ids plus the member ids of fused supernodes (fusion presets fold the aligner)."""
    ids = set()
    for n in nodes:
        ids.add(n.node_id)
        ids.update(m["node_id"] for m in n.attributes.get("members", []))
    return ids


class TestPhaseGatingInvariants(unittest.TestCase):
    """Phase membership is declared only by ``LayerGroup.active_in_phases`` (#37).

    ``docs/ARCHITECTURE.md`` §3: ungrouped nodes are active in every phase and a
    ``repeat=1`` group may be used purely to gate a block to a phase.
    """

    def test_vlm_vision_tower_is_declared_prefill_only_by_layer_groups(self) -> None:
        g = im.graph("mini_vlm")
        groups = g.get_layer_group_map()
        by_id = {n.node_id: n for n in g.nodes}
        vision = {grp.group_id for grp in g.layer_groups if grp.stage == "vision"}
        self.assertEqual(im.prefill_only_groups(g), vision)
        for nid in VLM_PHASE_BLOCK_NODES:
            grp = groups[by_id[nid].layer_group_id]
            self.assertEqual((grp.repeat, grp.active_in_phases), (1, ["prefill"]), nid)
        self.assertEqual(groups["vit_layer"].active_in_phases, ["prefill"])
        ungrouped = sorted(n.node_id for n in g.nodes if n.layer_group_id is None)
        self.assertEqual(ungrouped, ["multimodal_concat", "text_embed"])

    def test_prefill_only_layer_groups_are_not_billed_in_decode(self) -> None:
        """Group-level gating (``LayerGroup.active_in_phases``) removes prefill-only work from decode."""
        for model, chip in itertools.product(("mini_mla_sparse", "mini_vlm"), im.CHIPS):
            g = im.graph(model)
            gated = im.prefill_only_groups(g)
            self.assertTrue(gated)
            extra = VLM_DECODE_EXTRA if model == "mini_vlm" else None
            dec = im.simulate_cell(model, chip, "colocated_tp1", "decode", extra=extra)
            pre = im.simulate_cell(model, chip, "colocated_tp1", "prefill")
            with self.subTest(model=model, chip=chip):
                self.assertEqual([o.node_id for o in im.iter_ops(dec.op_results) if o.layer_group_id in gated], [])
                self.assertTrue([o.node_id for o in pre.op_results if o.layer_group_id in gated])

    def test_vlm_phase_block_and_ungrouped_nodes_follow_the_documented_rule(self) -> None:
        """(a) the ``repeat=1`` prefill-only prefix is absent from decode and present in
        prefill on every chip; (b) ungrouped nodes are billed in both phases."""
        g = im.graph("mini_vlm")
        ungrouped = {n.node_id for n in g.nodes if n.layer_group_id is None}
        self.assertTrue(ungrouped)
        for chip in im.CHIPS:
            dec = _billed(im.simulate_cell("mini_vlm", chip, "colocated_tp1", "decode", extra=VLM_DECODE_EXTRA))
            pre = _billed(im.simulate_cell("mini_vlm", chip, "colocated_tp1", "prefill"))
            with self.subTest(chip=chip):
                self.assertEqual(sorted(dec & set(VLM_PHASE_BLOCK_NODES)), [])
                self.assertEqual(sorted(pre & set(VLM_PHASE_BLOCK_NODES)), sorted(VLM_PHASE_BLOCK_NODES))
                self.assertLessEqual(ungrouped, dec)
                self.assertLessEqual(ungrouped, pre)

    def test_vlm_decode_concat_carries_no_image_bytes(self) -> None:
        """With ``M_vis = 0`` the image half of ``multimodal_concat`` is 0 bytes in decode."""
        for chip in im.CHIPS:
            r0 = im.ops_by_id(im.simulate_cell("mini_vlm", chip, "colocated_tp1", "decode", extra=VLM_DECODE_EXTRA))
            r1 = im.ops_by_id(im.simulate_cell("mini_vlm", chip, "colocated_tp1", "decode", extra={"M_vis": 1}))
            with self.subTest(chip=chip):
                self.assertGreater(r0["multimodal_concat"].hbm_act_kv_bytes, 0.0)
                self.assertLess(r0["multimodal_concat"].hbm_act_kv_bytes,
                                r1["multimodal_concat"].hbm_act_kv_bytes)

    def test_repeat_one_phase_block_round_trips_lowers_and_expands(self) -> None:
        """(c) a ``repeat=1`` prefill-only group survives JSON, the schema, every
        preset's lowering and ``expand_layer_groups()``."""
        g = im.graph("mini_vlm")
        blocks = {n.layer_group_id for n in g.nodes if n.node_id in VLM_PHASE_BLOCK_NODES}

        def phase_blocks(graph: SimGraph) -> dict:
            return {grp.group_id: (grp.repeat, grp.active_in_phases)
                    for grp in graph.layer_groups if grp.group_id in blocks}

        expected = dict.fromkeys(sorted(blocks), (1, ["prefill"]))
        rt = SimGraph.from_dict(json.loads(json.dumps(g.to_dict())))
        self.assertEqual(rt.to_dict(), g.to_dict())
        self.assertEqual(rt.validate(), [])
        self.assertEqual(phase_blocks(rt), expected)
        try:
            import jsonschema  # type: ignore
        except ImportError:  # pragma: no cover - stdlib gate
            jsonschema = None
        if jsonschema is not None:
            schema = _load(ROOT / "schemas" / "simgraph.schema.json")
            jsonschema.validate(instance=json.loads(json.dumps(g.to_dict())), schema=schema)
        for (dname, dep), preset in itertools.product(deployments().items(), PRESETS):
            for role in dep["roles"]:
                out = lower_graph(g, with_preset(dep, preset), role)
                with self.subTest(deployment=dname, preset=preset, role=role):
                    self.assertEqual(out.validate(), [])
                    self.assertEqual(phase_blocks(out), expected)
                    pre = _member_ids(out.nodes_for_phase("prefill"))
                    dec = _member_ids(out.nodes_for_phase("decode"))
                    self.assertLessEqual(set(VLM_PHASE_BLOCK_NODES), pre)
                    self.assertFalse(set(VLM_PHASE_BLOCK_NODES) & dec)
        flat = g.expand_layer_groups()
        self.assertEqual(flat.validate(), [])
        flat_ids = {n.node_id for n in flat.nodes}
        for nid in VLM_PHASE_BLOCK_NODES:
            self.assertEqual(sorted(i for i in flat_ids if i.split("__L")[0] == nid), [f"{nid}__L0"])


if __name__ == "__main__":
    unittest.main()
