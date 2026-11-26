"""Unit tests for ParallelismShardingPass, ShapeSpecializationPass and lower_graph (M1-03)."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from passes_support import (  # noqa: E402
    DENSE_FIXTURE,
    MOE_FIXTURES,
    PD_DEPLOYMENT_PATH,
    PRESETS,
    SINGLE_NODE_CLUSTER_PATH,
    collectives,
    count_members_safe,
    deployments,
    fixture_graphs,
    inserted,
    roundtrip,
    single_role_deployment,
    weight_signature,
    with_preset,
)
from roofsim.hardware.topology import ClusterTopology  # noqa: E402
from roofsim.ir.simgraph import OpType, SimGraph  # noqa: E402
from roofsim.passes import (  # noqa: E402
    FusionPass,
    ParallelismShardingPass,
    PassPipeline,
    ShapeSpecializationPass,
    lower_graph,
)
from roofsim.passes.sharding import (  # noqa: E402
    expected_world_size,
    expert_divisor,
    per_rank_divisors,
    validate_deployment_role,
)

SHARDING_KEYS = {"role", "tp", "dp", "ep", "pp", "cp", "per_rank"}
COLLECTIVE_KINDS = {"all_reduce", "all_to_all", "all_gather", "reduce_scatter", "p2p"}


def _ctx(dep: dict, role: str = "worker", **extra) -> dict:
    ctx = {"deployment": dep, "role": role}
    ctx.update(extra)
    return ctx


def _assert_annotated(tc: unittest.TestCase, graph: SimGraph, role: str) -> None:
    for node in graph.nodes:
        sh = node.execution.get("sharding")
        tc.assertIsInstance(sh, dict, node.node_id)
        tc.assertTrue(SHARDING_KEYS <= set(sh), node.node_id)
        tc.assertEqual(sh["role"], role)
        for key in ("weights", "compute", "activations"):
            tc.assertIsInstance(sh["per_rank"][key], int)
            tc.assertGreaterEqual(sh["per_rank"][key], 1)
        if node.op_type is OpType.COLLECTIVE:
            tc.assertIn(node.attributes.get("collective_kind"), COLLECTIVE_KINDS)
            tc.assertIn(node.attributes.get("parallelism"), {"tp", "ep", "pp", "cp"})
            tc.assertIsInstance(node.attributes.get("group_size"), int)
        for member in node.attributes.get("members", []) if node.op_type is OpType.FUSED_SUPERNODE else []:
            tc.assertTrue(SHARDING_KEYS <= set(member["execution"]["sharding"]), member["node_id"])


class LoweringMatrixTests(unittest.TestCase):
    """All fixtures x all presets x the TP / EP / P-D deployments."""

    def test_matrix_lowers_cleanly(self) -> None:
        graphs = fixture_graphs()
        for gname, graph in graphs.items():
            before = graph.to_dict()
            for dname, dep in deployments().items():
                for preset in PRESETS:
                    for role in dep["roles"]:
                        with self.subTest(graph=gname, deployment=dname, preset=preset, role=role):
                            d = with_preset(dep, preset)
                            out = lower_graph(graph, d, role)
                            self.assertEqual(out.validate(), [])
                            self.assertEqual(roundtrip(out).to_dict(), out.to_dict())
                            self.assertEqual(lower_graph(out, d, role).to_dict(), out.to_dict())
                            self.assertEqual(graph.to_dict(), before, "input mutated")
                            self.assertEqual(weight_signature(out), weight_signature(graph))
                            _assert_annotated(self, out, role)
                            if dname == "P-D":
                                kv = [n for n in out.nodes if n.op_type is OpType.KV_TRANSFER]
                                self.assertEqual(len(kv), 1)

    def test_pd_dep4_megamoe_end_to_end(self) -> None:
        dep = json.loads(PD_DEPLOYMENT_PATH.read_text(encoding="utf-8"))
        topo = ClusterTopology.load(SINGLE_NODE_CLUSTER_PATH)
        for name in MOE_FIXTURES:
            graph = fixture_graphs()[name]
            for role in dep["roles"]:
                with self.subTest(fixture=name, role=role):
                    out = lower_graph(graph, dep, role, topology=topo, bindings={"M": 64, "B": 2})
                    self.assertEqual(out.validate(), [])
                    mega = [
                        n for n in out.nodes
                        if n.op_type is OpType.FUSED_SUPERNODE
                        and n.attributes["fusion_kind"] == "comm_compute"
                    ]
                    self.assertEqual(len(mega), 1)
                    self.assertEqual(mega[0].execution["sharding"]["per_rank"]["weights"], 4)
                    # EP dispatch/combine live inside the supernode -> none inserted
                    self.assertEqual(collectives(out, "all_to_all"), [])
                    kv = [n for n in out.nodes if n.op_type is OpType.KV_TRANSFER]
                    self.assertEqual(len(kv), 1)
                    self.assertEqual(
                        {k: kv[0].attributes[k] for k in ("src_role", "dst_role", "layerwise_async", "kv_dtype")},
                        {"src_role": "prefill", "dst_role": "decode", "layerwise_async": True, "kv_dtype": "fp8_e4m3"},
                    )
                    # specialization reached into supernode members
                    m = mega[0].attributes["members"][0]
                    self.assertEqual(m["inputs"][0]["shape"][0], 64)


class CollectiveInsertionTests(unittest.TestCase):
    def test_degree_one_inserts_nothing(self) -> None:
        dep = single_role_deployment()
        for name, graph in fixture_graphs().items():
            for preset in PRESETS:
                with self.subTest(fixture=name, preset=preset):
                    out = lower_graph(graph, with_preset(dep, preset), "worker")
                    self.assertEqual(inserted(out), [])
                    self.assertEqual(len(collectives(out)), len(collectives(FusionPass().run(
                        graph, _ctx(with_preset(dep, preset))))))

    def test_tp8_dense_does_not_duplicate_existing_all_reduce(self) -> None:
        dense = fixture_graphs()[DENSE_FIXTURE]
        out = lower_graph(dense, deployments()["TP"], "worker")
        reduces = collectives(out, "all_reduce")
        self.assertEqual(len(reduces), 2)  # existing attention one + inserted MLP one
        existing = next(n for n in reduces if n.node_id == "dec_tp_all_reduce")
        self.assertNotIn("inserted_by", existing.execution["sharding"])
        self.assertEqual(existing.attributes["parallelism"], "tp")
        self.assertEqual(existing.attributes["group_size"], 8)
        new = next(n for n in reduces if n.node_id != "dec_tp_all_reduce")
        self.assertEqual(new.execution["sharding"]["inserted_by"], ParallelismShardingPass.name)
        self.assertEqual(new.attributes, {"collective_kind": "all_reduce", "parallelism": "tp", "group_size": 8})
        # payload == node inputs; inserted right before the second residual add
        self.assertEqual([t.name for t in new.inputs], ["mlp_out"])
        succ = [e.dst for e in out.edges if e.src == new.node_id]
        self.assertEqual(succ, ["dec_residual_2"])
        self.assertEqual(out.validate(), [])

    def test_tp_all_reduce_count_per_block(self) -> None:
        # one all_reduce per attention block + per MLP/MoE block (folded layer groups)
        expected = {
            "mini_dense_gqa": 2,
            "mini_sparse_moe": 2,
            "mini_mla_sparse": 4,
            "mini_vlm": 4,
            "mini_pd": 0,
        }
        dep = single_role_deployment(tp=4)
        for name, graph in fixture_graphs().items():
            with self.subTest(fixture=name):
                out = lower_graph(graph, dep, "worker")
                self.assertEqual(len(collectives(out, "all_reduce")), expected[name])
                self.assertEqual(lower_graph(out, dep, "worker").to_dict(), out.to_dict())

    def test_ep_inserts_dispatch_and_combine(self) -> None:
        moe = fixture_graphs()["mini_sparse_moe"]
        stripped = FusionPass().run(moe, _ctx(single_role_deployment()))
        # remove the hand-written a2a nodes by fusing nothing: build a variant without them
        g = SimGraph.from_dict(stripped.to_dict())
        for cid in ("dec_ep_dispatch", "dec_ep_combine"):
            node = next(n for n in g.nodes if n.node_id == cid)
            src = next(e for e in g.edges if e.dst == cid)
            outs = [e for e in g.edges if e.src == cid]
            for e in outs:
                e.src = src.src
                e.tensor_name = src.tensor_name
                dst = next(n for n in g.nodes if n.node_id == e.dst)
                for t in dst.inputs:
                    if t.name == node.outputs[0].name:
                        t.name = node.inputs[0].name
            g.edges = [e for e in g.edges if e is not src]
            g.nodes = [n for n in g.nodes if n.node_id != cid]
        self.assertEqual(g.validate(), [])
        out = lower_graph(g, single_role_deployment(ep=8), "worker")
        a2a = collectives(out, "all_to_all")
        self.assertEqual(len(a2a), 2)
        self.assertEqual({n.attributes["phase"] for n in a2a}, {"dispatch", "combine"})
        for n in a2a:
            self.assertEqual(n.attributes["parallelism"], "ep")
            self.assertEqual(n.attributes["group_size"], 8)
            self.assertIn("inserted_by", n.execution["sharding"])
        # existing fixture: annotated, not duplicated
        out2 = lower_graph(moe, single_role_deployment(ep=8), "worker")
        self.assertEqual(len(collectives(out2, "all_to_all")), 2)
        self.assertEqual(inserted(out2), [])

    def test_pp_inserts_one_p2p_per_boundary(self) -> None:
        dense = fixture_graphs()[DENSE_FIXTURE]
        out = lower_graph(dense, single_role_deployment(pp=2), "worker")
        p2p = collectives(out, "p2p")
        self.assertEqual(len(p2p), 1)  # decoder_layer -> lm_head_group
        self.assertEqual(p2p[0].attributes["count"], 1)
        self.assertEqual(p2p[0].attributes["parallelism"], "pp")
        vlm = lower_graph(fixture_graphs()["mini_vlm"], single_role_deployment(pp=4), "worker")
        p2p = collectives(vlm, "p2p")
        self.assertEqual(len(p2p), 2)  # vit_layer -> (ungrouped), decoder -> head
        self.assertTrue(all(n.attributes["count"] == 3 for n in p2p))

    def test_cp_inserts_all_gather_feeding_attention(self) -> None:
        out = lower_graph(fixture_graphs()[DENSE_FIXTURE], single_role_deployment(cp=2), "worker")
        ag = collectives(out, "all_gather")
        self.assertEqual(len(ag), 1)
        self.assertEqual([e.dst for e in out.edges if e.src == ag[0].node_id], ["dec_gqa_attn"])
        attn = next(n for n in out.nodes if n.node_id == "dec_gqa_attn")
        self.assertEqual(attn.execution["sharding"]["per_rank"]["compute"], 2)

    def test_pd_existing_kv_transfer_not_duplicated(self) -> None:
        pd_graph = fixture_graphs()["mini_pd"]
        dep = deployments()["P-D"]
        out = lower_graph(pd_graph, dep, "prefill")
        kv = [n for n in out.nodes if n.op_type is OpType.KV_TRANSFER]
        self.assertEqual([n.node_id for n in kv], ["pd_kv_transfer"])
        self.assertEqual(kv[0].attributes["src_role"], "prefill")
        self.assertEqual(kv[0].attributes["kv_dtype"], "fp8_e4m3")
        self.assertNotIn("inserted_by", kv[0].execution["sharding"])

    def test_colocated_never_adds_kv_transfer(self) -> None:
        out = lower_graph(fixture_graphs()[DENSE_FIXTURE], deployments()["TP"], "worker")
        self.assertFalse(any(n.op_type is OpType.KV_TRANSFER for n in out.nodes))


class DivisorRuleTests(unittest.TestCase):
    def test_rule_table(self) -> None:
        deg = {"tp": 4, "dp": 2, "ep": 8, "pp": 1, "cp": 2}
        self.assertEqual(per_rank_divisors("gemm", deg), {"weights": 4, "compute": 8, "activations": 8})
        self.assertEqual(per_rank_divisors("grouped_gemm", deg)["weights"], 8)
        self.assertEqual(per_rank_divisors("norm", deg), {"weights": 1, "compute": 2, "activations": 2})
        self.assertEqual(per_rank_divisors("collective", deg), {"weights": 1, "compute": 1, "activations": 1})
        self.assertEqual(per_rank_divisors("gemm", {**deg, "pp": 2}, pp_split=True)["weights"], 8)

    def test_dp_divides_nothing(self) -> None:
        base = {"tp": 1, "dp": 1, "ep": 1, "pp": 1, "cp": 1}
        for op in ("gemm", "attention", "grouped_gemm", "norm", "embedding"):
            self.assertEqual(per_rank_divisors(op, base), per_rank_divisors(op, {**base, "dp": 8}))

    def test_expert_divisor(self) -> None:
        self.assertEqual(expert_divisor(1, 8), 8)
        self.assertEqual(expert_divisor(8, 8), 8)
        self.assertEqual(expert_divisor(2, 4), 4)
        self.assertEqual(expert_divisor(3, 4), 12)

    def test_member_annotation_inside_supernode(self) -> None:
        out = lower_graph(fixture_graphs()[DENSE_FIXTURE], with_preset(deployments()["TP"], "vllm_default"), "worker")
        sn = next(n for n in out.nodes if n.op_type is OpType.FUSED_SUPERNODE)
        per = {m["op_type"]: m["execution"]["sharding"]["per_rank"] for m in sn.attributes["members"]}
        self.assertEqual(per["gemm"]["weights"], 8)
        self.assertEqual(sn.execution["sharding"]["per_rank"]["weights"], 8)


class DeploymentValidationTests(unittest.TestCase):
    def test_missing_role(self) -> None:
        with self.assertRaisesRegex(ValueError, "not found"):
            lower_graph(fixture_graphs()[DENSE_FIXTURE], deployments()["TP"], "nope")
        with self.assertRaisesRegex(ValueError, "required"):
            lower_graph(fixture_graphs()[DENSE_FIXTURE], deployments()["P-D"], None)

    def test_single_role_default(self) -> None:
        out = lower_graph(fixture_graphs()[DENSE_FIXTURE], deployments()["TP"], None)
        self.assertEqual(out.nodes[0].execution["sharding"]["role"], "worker")

    def test_inconsistent_rank_counts(self) -> None:
        dep = copy.deepcopy(deployments()["TP"])
        dep["roles"]["worker"]["tp"] = 4  # 4 != 8 bound ranks
        with self.assertRaisesRegex(ValueError, "resolve to 8 ranks"):
            lower_graph(fixture_graphs()[DENSE_FIXTURE], dep, "worker")
        dep = single_role_deployment(tp=2)
        dep["roles"]["worker"]["ep"] = 4  # ep > 2 bound ranks
        with self.assertRaisesRegex(ValueError, "exceeds"):
            lower_graph(fixture_graphs()[DENSE_FIXTURE], dep, "worker")
        dep = single_role_deployment()
        dep["roles"]["worker"]["tp"] = 0
        with self.assertRaisesRegex(ValueError, "positive integer"):
            lower_graph(fixture_graphs()[DENSE_FIXTURE], dep, "worker")

    def test_topology_resolution(self) -> None:
        topo = ClusterTopology.load(SINGLE_NODE_CLUSTER_PATH)
        dep = copy.deepcopy(deployments()["TP"])
        dep["roles"]["worker"]["node_bindings"] = ["node-0"]  # whole node via topology
        _, _, _, n = validate_deployment_role(dep, "worker", topo)
        self.assertEqual(n, 8)
        dep["roles"]["worker"]["tp"] = 2
        with self.assertRaises(ValueError):
            lower_graph(fixture_graphs()[DENSE_FIXTURE], dep, "worker", topology=topo)

    def test_expected_world_size(self) -> None:
        self.assertEqual(expected_world_size({"tp": 8, "dp": 1, "ep": 1, "pp": 1, "cp": 1}), 8)
        self.assertEqual(expected_world_size({"tp": 1, "dp": 4, "ep": 4, "pp": 1, "cp": 1}), 4)
        self.assertEqual(expected_world_size({"tp": 1, "dp": 1, "ep": 8, "pp": 1, "cp": 1}), 8)
        self.assertEqual(expected_world_size({"tp": 2, "dp": 1, "ep": 2, "pp": 2, "cp": 2}), 8)


class PassContractTests(unittest.TestCase):
    def test_each_pass_idempotent_and_pure(self) -> None:
        dep = with_preset(single_role_deployment(tp=2, ep=2, cp=2, pp=2), "sglang_megamoe")
        passes = [ShapeSpecializationPass(), FusionPass(), ParallelismShardingPass()]
        for name, graph in fixture_graphs().items():
            ctx = _ctx(dep, bindings={"M": 32, "B": 2})
            for p in passes:
                with self.subTest(fixture=name, pass_name=p.name):
                    before = graph.to_dict()
                    once = p.run(graph, ctx)
                    self.assertEqual(graph.to_dict(), before)
                    self.assertIsNot(once, graph)
                    self.assertEqual(once.validate(), [])
                    self.assertEqual(p.run(once, ctx).to_dict(), once.to_dict())

    def test_specialization_noop_without_bindings(self) -> None:
        g = fixture_graphs()[DENSE_FIXTURE]
        out = ShapeSpecializationPass().run(g, {})
        self.assertEqual(out.to_dict(), g.to_dict())
        self.assertIsNot(out, g)

    def test_pipeline_matches_lower_graph(self) -> None:
        dep = deployments()["EP"]
        g = fixture_graphs()["mini_sparse_moe"]
        pipe = PassPipeline([ShapeSpecializationPass(), FusionPass(), ParallelismShardingPass()])
        self.assertEqual(pipe.run(g, _ctx(dep)).to_dict(), lower_graph(g, dep, "worker").to_dict())

    def test_member_count_conserved_through_lowering(self) -> None:
        dep = with_preset(single_role_deployment(), "sglang_megamoe")
        for name, graph in fixture_graphs().items():
            out = lower_graph(graph, dep, "worker")
            self.assertEqual(count_members_safe(out), len(graph.nodes), name)

    def test_requires_deployment(self) -> None:
        with self.assertRaises(ValueError):
            ParallelismShardingPass().run(fixture_graphs()[DENSE_FIXTURE], {})


if __name__ == "__main__":
    unittest.main()
