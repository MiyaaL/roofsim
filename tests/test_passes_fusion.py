"""Unit tests for the fusion presets, custom fusion groups and graph_patch (M1-03)."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from passes_support import (  # noqa: E402
    DENSE_FIXTURE,
    MOE_FIXTURES,
    PRESETS,
    fixture_graphs,
    roundtrip,
    single_role_deployment,
    weight_bytes,
    weight_signature,
)
from roofsim.ir.simgraph import LayerGroup, OpType, SimEdge, SimGraph, SimNode, TensorMeta  # noqa: E402
from roofsim.passes.fusion import (  # noqa: E402
    EPILOGUE_RULE,
    FusionPass,
    FusionPreset,
    NodePattern,
    apply_fusion_groups,
    apply_preset,
    count_members,
    fuse_group,
    get_fusion_preset,
    list_fusion_presets,
    register_fusion_preset,
    rule_from_dict,
    unfuse_all,
    unfuse_group,
    unregister_fusion_preset,
    validate_graph_patch,
)


def _t(name: str, shape=None) -> TensorMeta:
    return TensorMeta(name=name, shape=list(shape or [4, 8]), dtype="bf16")


def _qkv_graph() -> SimGraph:
    """Separate Q/K/V gemms sharing one input and all feeding one attention."""
    g = SimGraph(graph_id="qkv", layer_groups=[LayerGroup("blk", repeat=3)])
    g.nodes = [
        SimNode("norm", OpType.NORM, [_t("x")], [_t("g", [8])], [_t("xn")], layer_group_id="blk"),
        SimNode("q", OpType.GEMM, [_t("xn")], [_t("wq", [8, 8])], [_t("q")], layer_group_id="blk"),
        SimNode("k", OpType.GEMM, [_t("xn")], [_t("wk", [8, 2])], [_t("k")], layer_group_id="blk"),
        SimNode("v", OpType.GEMM, [_t("xn")], [_t("wv", [8, 2])], [_t("v")], layer_group_id="blk"),
        SimNode("attn", OpType.ATTENTION, [_t("q"), _t("k"), _t("v")], [], [_t("o")], layer_group_id="blk"),
    ]
    g.edges = [
        SimEdge("norm", "q", tensor_name="xn"),
        SimEdge("norm", "k", tensor_name="xn"),
        SimEdge("norm", "v", tensor_name="xn"),
        SimEdge("q", "attn", tensor_name="q"),
        SimEdge("k", "attn", tensor_name="k"),
        SimEdge("v", "attn", tensor_name="v"),
    ]
    return g


def _fusion_ctx(preset: str, **extra) -> dict:
    dep = single_role_deployment()
    dep["fusions"]["preset"] = preset
    dep["fusions"].update(extra.pop("fusions", {}))
    ctx = {"deployment": dep, "role": "worker"}
    ctx.update(extra)
    return ctx


class PresetRegistryTests(unittest.TestCase):
    def test_required_presets_registered(self) -> None:
        self.assertTrue(set(PRESETS) <= set(list_fusion_presets()))

    def test_unknown_preset_lists_known(self) -> None:
        with self.assertRaises(ValueError) as cm:
            get_fusion_preset("does_not_exist")
        for name in PRESETS:
            self.assertIn(name, str(cm.exception))
        with self.assertRaises(ValueError):
            FusionPass().run(fixture_graphs()[DENSE_FIXTURE], _fusion_ctx("does_not_exist"))

    def test_register_custom_preset_and_duplicate(self) -> None:
        preset = FusionPreset("unit_epilogue_only", (EPILOGUE_RULE,))
        register_fusion_preset(preset)
        try:
            with self.assertRaises(ValueError):
                register_fusion_preset(preset)
            register_fusion_preset(preset, overwrite=True)
            out = FusionPass().run(fixture_graphs()[DENSE_FIXTURE], _fusion_ctx("unit_epilogue_only"))
            self.assertTrue(any(n.op_type is OpType.FUSED_SUPERNODE for n in out.nodes))
        finally:
            unregister_fusion_preset("unit_epilogue_only")
        self.assertNotIn("unit_epilogue_only", list_fusion_presets())

    def test_preset_dict_roundtrip(self) -> None:
        for name in PRESETS:
            preset = get_fusion_preset(name)
            clone = FusionPreset.from_dict(json.loads(json.dumps(preset.to_dict())))
            self.assertEqual(clone.to_dict(), preset.to_dict())

    def test_bad_rule_definitions(self) -> None:
        with self.assertRaises(ValueError):
            NodePattern.of("not_an_op")
        with self.assertRaises(ValueError):
            rule_from_dict({"kind": "mystery", "name": "x"})
        with self.assertRaises(ValueError):
            rule_from_dict(
                {
                    "kind": "chain",
                    "name": "x",
                    "anchor": {"op_types": ["gemm"]},
                    "absorb": {"op_types": ["norm"]},
                    "fusion_kind": "bogus",
                }
            )


class PresetBehaviourTests(unittest.TestCase):
    def test_none_is_identity(self) -> None:
        for name, graph in fixture_graphs().items():
            with self.subTest(fixture=name):
                self.assertEqual(apply_preset(graph, "none").to_dict(), graph.to_dict())

    def test_epilogue_chain_fusion_on_dense(self) -> None:
        out = apply_preset(fixture_graphs()[DENSE_FIXTURE], "vllm_default")
        supers = [n for n in out.nodes if n.op_type is OpType.FUSED_SUPERNODE]
        self.assertEqual(len(supers), 1)
        node = supers[0]
        self.assertEqual([m["op_type"] for m in node.attributes["members"]], ["gemm", "activation"])
        self.assertEqual(node.attributes["fusion_kind"], "compute_hbm")
        self.assertEqual(node.execution["fusion_group_id"], node.node_id)
        # residual adds (second operand from outside the chain) are never absorbed
        self.assertTrue(all(m["op_type"] != "elementwise" for m in node.attributes["members"]))

    def test_qkv_sibling_fusion(self) -> None:
        g = _qkv_graph()
        out = apply_preset(g, "vllm_default")
        supers = [n for n in out.nodes if n.op_type is OpType.FUSED_SUPERNODE]
        self.assertEqual(len(supers), 1)
        sn = supers[0]
        self.assertEqual({m["node_id"] for m in sn.attributes["members"]}, {"q", "k", "v"})
        self.assertEqual([t.name for t in sn.inputs], ["xn"])
        self.assertEqual({t.name for t in sn.outputs}, {"q", "k", "v"})
        self.assertEqual(sn.layer_group_id, "blk")
        # duplicate external edges collapsed: norm -> sn once
        self.assertEqual(sum(1 for e in out.edges if e.src == "norm"), 1)
        self.assertEqual(out.validate(), [])
        self.assertEqual(unfuse_group(out, sn.node_id).to_dict(), g.to_dict())

    def test_megamoe_collapses_moe_block(self) -> None:
        graphs = fixture_graphs()
        for name in MOE_FIXTURES:
            with self.subTest(fixture=name):
                mega = apply_preset(graphs[name], "sglang_megamoe")
                unfused = apply_preset(graphs[name], "deepep_unfused")
                self.assertLess(len(mega.nodes), len(unfused.nodes))
                comm = [
                    n
                    for n in mega.nodes
                    if n.op_type is OpType.FUSED_SUPERNODE
                    and n.attributes["fusion_kind"] == "comm_compute"
                ]
                self.assertEqual(len(comm), 1)
                ops = [m["op_type"] for m in comm[0].attributes["members"]]
                self.assertEqual(ops, ["moe_router", "collective", "grouped_gemm", "collective"])
                # deepep keeps dispatch/combine as standalone collectives
                a2a = [
                    n for n in unfused.nodes
                    if n.op_type is OpType.COLLECTIVE
                    and n.attributes.get("collective_kind") == "all_to_all"
                ]
                self.assertEqual(len(a2a), 2)

    def test_megamoe_identical_to_deepep_on_dense(self) -> None:
        dense = fixture_graphs()[DENSE_FIXTURE]
        self.assertEqual(
            apply_preset(dense, "sglang_megamoe").to_dict(),
            apply_preset(dense, "deepep_unfused").to_dict(),
        )

    def test_conservation_roundtrip_and_unfuse_for_all_fixtures(self) -> None:
        for name, graph in fixture_graphs().items():
            for preset in PRESETS:
                with self.subTest(fixture=name, preset=preset):
                    before = graph.to_dict()
                    out = apply_preset(graph, preset)
                    self.assertEqual(graph.to_dict(), before, "input mutated")
                    self.assertEqual(out.validate(), [])
                    self.assertEqual(roundtrip(out).to_dict(), out.to_dict())
                    self.assertAlmostEqual(weight_bytes(out), weight_bytes(graph))
                    self.assertEqual(weight_signature(out), weight_signature(graph))
                    self.assertEqual(count_members(out), len(graph.nodes))
                    self.assertEqual(apply_preset(out, preset).to_dict(), out.to_dict())
                    self.assertEqual(unfuse_all(out).to_dict(), before)

    def test_fused_groups_stay_inside_one_layer_group(self) -> None:
        for name, graph in fixture_graphs().items():
            for preset in PRESETS:
                out = apply_preset(graph, preset)
                for node in out.nodes:
                    if node.op_type is not OpType.FUSED_SUPERNODE:
                        continue
                    groups = {m.get("layer_group_id") for m in node.attributes["members"]}
                    self.assertEqual(groups, {node.layer_group_id}, f"{name}/{preset}")


class CustomGroupAndPatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dense = fixture_graphs()[DENSE_FIXTURE]

    def test_custom_group_fields(self) -> None:
        groups = [
            {
                "group_id": "attn_block",
                "member_node_ids": ["dec_qkv_proj", "dec_gqa_attn", "dec_o_proj"],
                "fusion_kind": "compute_hbm",
                "comm_sm_fraction": 0.25,
            }
        ]
        out = FusionPass().run(self.dense, _fusion_ctx("none", fusions={"custom_fusion_groups": groups}))
        sn = {n.node_id: n for n in out.nodes}["attn_block"]
        self.assertEqual(sn.op_type, OpType.FUSED_SUPERNODE)
        self.assertEqual(sn.execution, {"fusion_group_id": "attn_block", "comm_sm_fraction": 0.25})
        self.assertEqual(
            [m["node_id"] for m in sn.attributes["members"]],
            ["dec_qkv_proj", "dec_gqa_attn", "dec_o_proj"],
        )
        self.assertEqual(len(sn.attributes["internal_edges"]), 2)
        # kv_cache is a graph input with no producer: it crosses the boundary
        self.assertEqual([t.name for t in sn.inputs], ["normed", "kv_cache"])
        self.assertEqual([t.name for t in sn.outputs], ["attn_proj"])
        self.assertEqual([t.name for t in sn.weights], ["w_qkv", "w_o"])
        self.assertEqual(out.validate(), [])

    def test_graph_patch_after_preset_and_unfuse_preset_group(self) -> None:
        fused = FusionPass().run(self.dense, _fusion_ctx("vllm_default"))
        preset_gid = next(n.node_id for n in fused.nodes if n.op_type is OpType.FUSED_SUPERNODE)
        patch = {
            "schema_version": "0.1",
            "fusion_groups": [
                {
                    "group_id": "mlp",
                    "member_node_ids": ["dec_gate_up_proj", "dec_silu", "dec_down_proj"],
                }
            ],
            "unfuse": [preset_gid],
        }
        ctx = _fusion_ctx("vllm_default", graph_patch=patch)
        out = FusionPass().run(self.dense, ctx)
        ids = {n.node_id for n in out.nodes}
        self.assertIn("mlp", ids)
        self.assertNotIn(preset_gid, ids)
        self.assertEqual(FusionPass().run(out, ctx).to_dict(), out.to_dict())
        self.assertEqual(count_members(out), len(self.dense.nodes))

    def test_graph_patch_loaded_from_path(self) -> None:
        patch = {
            "schema_version": "0.1",
            "fusion_groups": [{"group_id": "head", "member_node_ids": ["final_norm", "lm_head"]}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "graph_patch.json"
            path.write_text(json.dumps(patch), encoding="utf-8")
            out = FusionPass().run(self.dense, _fusion_ctx("none", fusions={"graph_patch_path": str(path)}))
        self.assertIn("head", {n.node_id for n in out.nodes})

    def test_unfuse_restores_exactly(self) -> None:
        fused = fuse_group(self.dense, "mlp", ["dec_mlp_norm", "dec_gate_up_proj", "dec_silu"])
        self.assertEqual(unfuse_group(fused, "mlp").to_dict(), self.dense.to_dict())
        via_patch = apply_fusion_groups(fused, [], unfuse=["mlp"])
        self.assertEqual(via_patch.to_dict(), self.dense.to_dict())

    def test_nested_fusion_and_out_of_order_unfuse(self) -> None:
        a = fuse_group(self.dense, "inner", ["dec_gate_up_proj", "dec_silu"])
        b = fuse_group(a, "outer", ["dec_mlp_norm", "inner", "dec_down_proj"])
        c = fuse_group(b, "attn", ["dec_qkv_proj", "dec_gqa_attn"])
        self.assertEqual(count_members(c), len(self.dense.nodes))
        self.assertAlmostEqual(weight_bytes(c), weight_bytes(self.dense))
        # unfuse in creation order (not LIFO) still converges on the original
        d = unfuse_group(c, "outer")
        d = unfuse_group(d, "attn")
        d = unfuse_group(d, "inner")
        self.assertEqual(d.validate(), [])
        self.assertEqual(
            sorted(json.dumps(n.to_dict(), sort_keys=True) for n in d.nodes),
            sorted(json.dumps(n.to_dict(), sort_keys=True) for n in self.dense.nodes),
        )
        self.assertEqual(
            sorted(json.dumps(e.to_dict(), sort_keys=True) for e in d.edges),
            sorted(json.dumps(e.to_dict(), sort_keys=True) for e in self.dense.edges),
        )

    # --- negative cases ------------------------------------------------------
    def _run_patch(self, patch: dict) -> None:
        FusionPass().run(self.dense, _fusion_ctx("none", graph_patch=patch))

    def test_bad_patch_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown node ids"):
            self._run_patch({"fusion_groups": [{"group_id": "g", "member_node_ids": ["nope"]}]})
        with self.assertRaisesRegex(ValueError, "unknown fusion group"):
            self._run_patch({"unfuse": ["never_fused"]})
        with self.assertRaisesRegex(ValueError, "not a fused_supernode|unknown fusion group"):
            self._run_patch({"unfuse": ["lm_head"]})

    def test_overlapping_groups(self) -> None:
        with self.assertRaisesRegex(ValueError, "two fusion groups"):
            self._run_patch(
                {
                    "fusion_groups": [
                        {"group_id": "a", "member_node_ids": ["dec_silu", "dec_down_proj"]},
                        {"group_id": "b", "member_node_ids": ["dec_gate_up_proj", "dec_silu"]},
                    ]
                }
            )

    def test_duplicate_group_id(self) -> None:
        with self.assertRaisesRegex(ValueError, "Duplicate fusion group id"):
            self._run_patch(
                {
                    "fusion_groups": [
                        {"group_id": "a", "member_node_ids": ["dec_silu"]},
                        {"group_id": "a", "member_node_ids": ["lm_head"]},
                    ]
                }
            )

    def test_cyclic_group(self) -> None:
        # qkv -> attn -> o_proj: fusing {qkv, o_proj} without attn re-enters the group
        with self.assertRaisesRegex(ValueError, "not convex"):
            self._run_patch(
                {"fusion_groups": [{"group_id": "c", "member_node_ids": ["dec_qkv_proj", "dec_o_proj"]}]}
            )

    def test_cross_layer_group(self) -> None:
        with self.assertRaisesRegex(ValueError, "multiple layer groups"):
            self._run_patch(
                {"fusion_groups": [{"group_id": "x", "member_node_ids": ["dec_residual_2", "final_norm"]}]}
            )
        with self.assertRaisesRegex(ValueError, "multiple layer groups"):
            self._run_patch(
                {"fusion_groups": [{"group_id": "x", "member_node_ids": ["embed", "dec_input_norm"]}]}
            )

    def test_patch_structural_validation(self) -> None:
        bad = [
            [],
            {"schema_version": "9.9"},
            {"extra": 1},
            {"fusion_groups": {}},
            {"fusion_groups": [{"member_node_ids": ["a"]}]},
            {"fusion_groups": [{"group_id": "g", "member_node_ids": []}]},
            {"fusion_groups": [{"group_id": "g", "member_node_ids": ["a"], "fusion_kind": "x"}]},
            {"fusion_groups": [{"group_id": "g", "member_node_ids": ["a"], "comm_sm_fraction": 1.5}]},
            {"unfuse": "g"},
        ]
        for patch in bad:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                validate_graph_patch(patch)
        validate_graph_patch({"schema_version": "0.1", "fusion_groups": [], "unfuse": []})

    def test_group_id_collision(self) -> None:
        with self.assertRaisesRegex(ValueError, "collides"):
            self._run_patch({"fusion_groups": [{"group_id": "lm_head", "member_node_ids": ["dec_silu"]}]})

    def test_pass_does_not_mutate_input(self) -> None:
        before = copy.deepcopy(self.dense.to_dict())
        FusionPass().run(self.dense, _fusion_ctx("sglang_megamoe"))
        self.assertEqual(self.dense.to_dict(), before)


if __name__ == "__main__":
    unittest.main()
