"""Stdlib tests for the transport-agnostic API layer (run without FastAPI)."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from api_support import ROOT, base_args, cli_json_records, graph_path, load, run_cli, sim_body  # noqa: E402
from roofsim.api import service  # noqa: E402
from roofsim.api.documents import (  # noqa: E402
    DocumentError,
    ResourceCatalogue,
    detect_document,
    reject_server_paths,
    validate_document,
)
from roofsim.cli import _detect_from_data  # noqa: E402
from roofsim.engine.sweep import UnboundSymbolsError, UsageError  # noqa: E402
from roofsim.ir.simgraph import SimGraph  # noqa: E402
from roofsim.passes.fusion import FusionPass  # noqa: E402
from roofsim.passes.pipeline import lower_graph  # noqa: E402

CONFIG_FILES = sorted((ROOT / "configs").rglob("*.json"))


def corrupted_variants(doc: dict) -> list[dict]:
    out = []
    bad_version = copy.deepcopy(doc)
    bad_version["schema_version"] = "9.9"
    out.append(bad_version)
    if "nodes" in doc and doc["nodes"]:
        dup = copy.deepcopy(doc)
        dup["nodes"].append(copy.deepcopy(dup["nodes"][0]))
        out.append(dup)
        dangling = copy.deepcopy(doc)
        dangling["edges"].append({"src": "ghost", "dst": doc["nodes"][0]["node_id"]})
        out.append(dangling)
    if "roles" in doc:
        empty = copy.deepcopy(doc)
        empty["roles"] = {}
        out.append(empty)
    if "scenarios" in doc:
        empty = copy.deepcopy(doc)
        empty["scenarios"] = []
        out.append(empty)
    if "chip_profiles" in doc:
        broken = copy.deepcopy(doc)
        broken["cluster_nodes"] = "not-a-list"
        out.append(broken)
    out.append({"hello": "world"})
    return out


class TestValidateParity(unittest.TestCase):
    def _cli(self, path: Path) -> tuple[int, str]:
        code, out, _ = run_cli(["validate", str(path)])
        return code, out

    def test_every_config_and_corruption_agrees_with_cli(self):
        self.assertTrue(CONFIG_FILES)
        n = 0
        with tempfile.TemporaryDirectory() as d:
            for path in CONFIG_FILES:
                doc = load(path)
                for i, variant in enumerate([doc, *corrupted_variants(doc)]):
                    p = Path(d) / f"{path.stem}.{i}.json"
                    p.write_text(json.dumps(variant), encoding="utf-8")
                    code, out, _ = run_cli(["validate", str(p)])
                    res = validate_document(variant)
                    with self.subTest(file=path.name, variant=i):
                        self.assertEqual(res["valid"], code == 0, (res, out))
                        if res["errors"] and res["errors"][0].startswith("parse error"):
                            self.assertIn("parse error", out)
                        else:
                            self.assertIn(f"({res['kind']})", out)
                            for err in res["errors"]:
                                self.assertIn(err, out)
                    n += 1
        self.assertGreater(n, 2 * len(CONFIG_FILES))

    def test_cli_uses_shared_detector(self):
        self.assertIs(_detect_from_data, detect_document)

    def test_expected_kind_mismatch(self):
        res = validate_document(load(graph_path()), "workload")
        self.assertFalse(res["valid"])
        self.assertEqual(res["kind"], "simgraph")
        self.assertIn("expected a workload document", res["errors"][0])

    def test_non_object(self):
        self.assertFalse(validate_document([1, 2])["valid"])


class TestCliParity(unittest.TestCase):
    def test_simulate_records_equal_cli(self):
        for name in ("mini_dense_gqa", "mini_sparse_moe", "mini_mla_sparse"):
            with self.subTest(graph=name):
                cli = cli_json_records(["simulate", *base_args(graph_path(name))])
                api = service.simulate(sim_body(name))
                self.assertEqual(api["records"], cli)
                self.assertEqual(api["format"], "roofsim.results.v0.1")
                self.assertEqual(len(api["summary"]), len(cli))
                self.assertTrue(api["ops"])
                self.assertIn("bound_type", api["ops"][0])
                self.assertIn("arithmetic_intensity", api["ops"][0])
                self.assertIn("tokens_per_s", api["records"][0]["metrics"])

    def test_simulate_options_equal_cli(self):
        argv = ["simulate", *base_args(), "--scenario", "decode_32k_bs16", "--mode", "calibrated",
                "--role", "decode"]
        cli = cli_json_records(argv)
        api = service.simulate(sim_body(scenario="decode_32k_bs16", mode="calibrated", role="decode"))
        self.assertEqual(api["records"], cli)
        self.assertEqual(len(cli), 1)

    def test_sweep_records_equal_cli(self):
        argv = ["sweep", *base_args(), "--param", "batch_size_per_gpu=1,4",
                "--param", "roles.decode.ep=4,3"]
        cli = cli_json_records(argv)
        api = service.sweep(sim_body(params={"batch_size_per_gpu": [1, 4], "roles.decode.ep": [4, 3]}))
        self.assertEqual(api["records"], cli)
        self.assertEqual(api["n_points"], 8)
        self.assertGreater(api["n_error"], 0)
        self.assertTrue(any(r["status"] == "error" for r in api["records"]))

    def test_sweep_cap(self):
        body = sim_body(params={"batch_size_per_gpu": list(range(1, 11))})
        with self.assertRaises(service.SweepTooLargeError) as cm:
            service.sweep(body, max_points=19)
        self.assertEqual(cm.exception.n_points, 20)
        self.assertEqual(service.sweep(body, max_points=20)["n_points"], 20)

    def test_param_specs(self):
        self.assertEqual(service.param_specs({"a": [1, True, "x"]}), ["a=1,true,x"])
        for bad in ({"a": []}, {"a": "1,2"}, {"a": ["x,y"]}, {"a": [1.5]}):
            with self.subTest(bad=bad), self.assertRaises(DocumentError):
                service.param_specs(bad)

    def test_unbound_symbols(self):
        body = sim_body()
        body["graph"]["nodes"][0]["inputs"][0]["shape"] = ["ZZ", 4]
        with self.assertRaises(UnboundSymbolsError) as cm:
            service.simulate(body)
        self.assertIn("ZZ", cm.exception.symbols)

    def test_domain_errors(self):
        with self.assertRaises(UsageError):
            service.simulate(sim_body(scenario="nope"))
        with self.assertRaises(UsageError):
            service.simulate(sim_body(role="ghost"))
        bad = sim_body()
        bad["deployment"]["fusions"]["preset"] = "no_such_preset"
        with self.assertRaises(ValueError):
            service.simulate(bad)
        with self.assertRaises(DocumentError):
            service.simulate(sim_body(graph_patch={"bogus": 1}))
        with self.assertRaises(DocumentError):
            service.simulate(sim_body(bindings={"B": "x"}))
        swapped = sim_body()
        swapped["graph"], swapped["workload"] = swapped["workload"], swapped["graph"]
        with self.assertRaises(DocumentError):
            service.simulate(swapped)


class TestServerPathGuards(unittest.TestCase):
    def test_graph_patch_path_rejected(self):
        body = sim_body()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "patch.json"
            p.write_text('{"fusion_groups": [], "unfuse": []}', encoding="utf-8")
            body["deployment"]["fusions"]["graph_patch_path"] = str(p)
            with mock.patch("roofsim.passes.fusion.load_graph_patch") as loader:
                with self.assertRaises(DocumentError) as cm:
                    service.simulate(body)
                with self.assertRaises(DocumentError):
                    service.lower(body["graph"], body["deployment"], "decode")
                loader.assert_not_called()
        self.assertIn("graph_patch_path", str(cm.exception))

    def test_calibration_profile_path_rejected(self):
        hw = sim_body()["hardware"]
        chip = next(iter(hw["chip_profiles"]))
        hw["chip_profiles"][chip].setdefault("efficiency_model", {})["calibration_profile"] = "/etc/passwd"
        with self.assertRaises(DocumentError):
            reject_server_paths(hardware=hw)
        hw["chip_profiles"][chip]["efficiency_model"]["calibration_profile"] = [{"m": 1, "n": 1, "k": 1}]
        reject_server_paths(hardware=hw)


class TestGraphOps(unittest.TestCase):
    GROUP = {"group_id": "qkv_attn", "member_node_ids": ["dec_qkv_proj", "dec_gqa_attn"]}

    def test_fuse_unfuse_roundtrip(self):
        g = load(graph_path())
        a = service.fuse(g, self.GROUP)
        b = service.fuse(a["graph"], {"group_id": "router", "member_node_ids": ["dec_moe_norm", "dec_moe_router"]},
                         a["graph_patch"])
        self.assertEqual(len(b["graph_patch"]["fusion_groups"]), 2)
        c = service.unfuse(b["graph"], "qkv_attn", b["graph_patch"])
        d = service.unfuse(c["graph"], "router", c["graph_patch"])
        self.assertEqual(d["graph"], g)
        self.assertEqual(d["graph_patch"]["fusion_groups"], [])

    def test_fuse_equals_lower_graph(self):
        g = load(graph_path())
        dep = load(ROOT / "configs/deployments/pd_dep4_megamoe.json")
        res = service.fuse(g, self.GROUP, deployment=dep)
        fused_only = FusionPass().run(SimGraph.from_dict(g), {"deployment": dep, "graph_patch": res["graph_patch"]})
        self.assertEqual(res["graph"], fused_only.to_dict())
        lowered = lower_graph(SimGraph.from_dict(g), dep, "decode", graph_patch=res["graph_patch"])
        via_api = service.lower(g, dep, "decode", graph_patch=res["graph_patch"])["graph"]
        self.assertEqual(via_api, lowered.to_dict())
        self.assertIn("qkv_attn", {n["node_id"] for n in via_api["nodes"]})

    def test_unfuse_preset_group_goes_to_patch_unfuse(self):
        g = load(graph_path())
        dep = load(ROOT / "configs/deployments/pd_dep4_megamoe.json")
        fused = service.apply_patch(SimGraph.from_dict(g), service.empty_patch(), dep["fusions"])
        preset_ids = [n.node_id for n in fused.nodes if n.op_type.value == "fused_supernode"]
        self.assertTrue(preset_ids)
        out = service.unfuse(fused.to_dict(), preset_ids[0], None, deployment=dep)
        self.assertEqual(out["graph_patch"]["unfuse"], [preset_ids[0]])
        self.assertNotIn(preset_ids[0], {n["node_id"] for n in out["graph"]["nodes"]})

    def test_invalid_groups(self):
        g = load(graph_path())
        cases = {
            "unknown": ["nope"],
            "cross_layer_group": ["embed", "dec_input_norm"],
            "cycle": ["dec_qkv_proj", "dec_o_proj"],
        }
        for label, members in cases.items():
            with self.subTest(label), self.assertRaises(ValueError):
                service.fuse(g, {"group_id": "x", "member_node_ids": members})
        a = service.fuse(g, self.GROUP)
        with self.assertRaises(ValueError):  # overlap with an existing patch group
            service.fuse(a["graph"], {"group_id": "y", "member_node_ids": ["dec_gqa_attn", "dec_o_proj"]},
                         a["graph_patch"])
        with self.assertRaises(DocumentError):  # duplicate group id
            service.fuse(a["graph"], self.GROUP, a["graph_patch"])
        with self.assertRaises(ValueError):
            service.unfuse(g, "never_fused")

    # -- apply ------------------------------------------------------------------ #
    MOE_DEP = ROOT / "configs/deployments/pd_dep4_megamoe.json"

    def _preset_ids(self, graph: dict) -> list[str]:
        return [n["node_id"] for n in graph["nodes"] if n["op_type"] == "fused_supernode"]

    def test_apply_equals_fuse_result(self):
        g = load(graph_path())
        a = service.fuse(g, self.GROUP)
        b = service.fuse(a["graph"], {"group_id": "router", "member_node_ids": ["dec_moe_norm", "dec_moe_router"]},
                         a["graph_patch"])
        self.assertEqual(service.apply(g, b["graph_patch"])["graph"], b["graph"])
        # a graph already returned by fuse is accepted too (patch groups are stripped first)
        self.assertEqual(service.apply(b["graph"], b["graph_patch"])["graph"], b["graph"])
        self.assertEqual(service.apply(b["graph"], a["graph_patch"])["graph"], a["graph"])
        dep = load(self.MOE_DEP)
        c = service.fuse(g, self.GROUP, deployment=dep)
        self.assertEqual(service.apply(g, c["graph_patch"], deployment=dep)["graph"], c["graph"])

    def test_apply_equals_lower_graph_fusion_stage(self):
        g = load(graph_path())
        dep = load(self.MOE_DEP)
        for patch in (None, {"fusion_groups": [self.GROUP]}, {"unfuse": [self._preset_ids(
                service.apply(g, None, deployment=dep)["graph"])[0]]}):
            with self.subTest(patch=patch):
                ref = FusionPass().run(SimGraph.from_dict(g), {"deployment": dep, "graph_patch": patch})
                self.assertEqual(service.apply(g, patch, deployment=dep)["graph"], ref.to_dict())

    def test_apply_empty_patch(self):
        g = load(graph_path())
        for patch in (None, {}, service.empty_patch()):
            with self.subTest(patch=patch):
                self.assertEqual(service.apply(g, patch)["graph"], g)
        dep = load(self.MOE_DEP)
        preset_only = service.apply(g, None, deployment=dep)["graph"]
        self.assertEqual(preset_only, service.apply_patch(SimGraph.from_dict(g), {}, dep["fusions"]).to_dict())
        self.assertTrue(self._preset_ids(preset_only))

    def test_apply_unfuse_only_patch(self):
        g = load(graph_path())
        dep = load(self.MOE_DEP)
        preset_id = self._preset_ids(service.apply(g, None, deployment=dep)["graph"])[0]
        out = service.apply(g, {"unfuse": [preset_id]}, deployment=dep)["graph"]
        self.assertNotIn(preset_id, {n["node_id"] for n in out["nodes"]})
        self.assertEqual(out, g)  # only the preset fused something
        with self.assertRaises(service.DeploymentRequiredError) as cm:
            service.apply(g, {"unfuse": [preset_id]})
        self.assertEqual(cm.exception.group_ids, [preset_id])
        self.assertIn(preset_id, str(cm.exception))
        self.assertIn("deployment", str(cm.exception))
        self.assertIsInstance(cm.exception, DocumentError)

    def test_deployment_required_for_fuse_and_unfuse(self):
        g = load(graph_path())
        dep = load(self.MOE_DEP)
        preset_id = self._preset_ids(service.apply(g, None, deployment=dep)["graph"])[0]
        with self.assertRaises(service.DeploymentRequiredError):
            service.fuse(g, self.GROUP, {"unfuse": [preset_id]})
        with self.assertRaises(service.DeploymentRequiredError):
            service.unfuse(g, preset_id)
        with self.assertRaises(service.DeploymentRequiredError):
            service.unfuse(g, "qkv_attn", {"fusion_groups": [self.GROUP], "unfuse": [preset_id]})
        # a supernode already present in the graph can be unfused without a preset
        fused = service.apply(g, None, deployment=dep)["graph"]
        self.assertEqual(service.unfuse(fused, preset_id)["graph"], g)
        # with a deployment an unknown id is a plain domain error, not deployment_required
        with self.assertRaises(ValueError) as cm:
            service.apply(g, {"unfuse": ["ghost"]}, deployment=dep)
        self.assertNotIsInstance(cm.exception, service.DeploymentRequiredError)

    def test_apply_negative_cases(self):
        g = load(graph_path())
        cases = {
            "unknown": ["nope"],
            "cross_layer_group": ["embed", "dec_input_norm"],
            "cycle": ["dec_qkv_proj", "dec_o_proj"],
        }
        for label, members in cases.items():
            with self.subTest(label), self.assertRaises(ValueError):
                service.apply(g, {"fusion_groups": [{"group_id": "x", "member_node_ids": members}]})
        overlap = {"fusion_groups": [self.GROUP, {"group_id": "y", "member_node_ids": ["dec_gqa_attn", "dec_o_proj"]}]}
        with self.assertRaises(ValueError):
            service.apply(g, overlap)
        with self.assertRaises(DocumentError):
            service.apply(g, {"fusion_groups": "bad"})
        bad_dep = load(self.MOE_DEP)
        bad_dep["fusions"]["preset"] = "no_such_preset"
        with self.assertRaises(ValueError):
            service.apply(g, None, deployment=bad_dep)
        path_dep = load(self.MOE_DEP)
        path_dep["fusions"]["graph_patch_path"] = "/etc/passwd"
        with self.assertRaises(DocumentError):
            service.apply(g, None, deployment=path_dep)

    def test_expand(self):
        g = load(graph_path())
        out = service.expand(g)["graph"]
        self.assertEqual(out["layer_groups"], [])
        self.assertGreater(len(out["nodes"]), len(g["nodes"]))

    def test_hardware_routes(self):
        hw = load(ROOT / "configs/hardware/cluster_hetero_pd_b300_h200.json")
        dep = load(ROOT / "configs/deployments/pd_dep4_megamoe.json")
        node_ids = [n["id"] for n in hw["cluster_nodes"] if n["kind"] == "compute_node"]
        bindings = {"prefill": [f"{node_ids[0]}:0-3"], "decode": [f"{node_ids[-1]}:0-3"]}
        out = service.hardware_routes(hw, bindings)
        self.assertEqual(out["roles"]["prefill"]["n_ranks"], 4)
        self.assertIn("effective_bw_gbps", out["roles"]["decode"]["collective_route"])
        self.assertEqual(len(out["p2d_routes"]), 1)
        self.assertEqual(out["p2d_routes"][0]["src_role"], "prefill")
        self.assertFalse(out["p2d_routes"][0]["route"]["is_intra_node"])
        same = service.hardware_routes(
            load(ROOT / "configs/hardware/cluster_b300_single_node.json"),
            {r: c["node_bindings"] for r, c in dep["roles"].items()},
        )
        self.assertTrue(same["p2d_routes"][0]["route"]["is_intra_node"])
        with self.assertRaises(DocumentError):
            service.hardware_routes(hw, {"a": [f"{node_ids[0]}:0"]}, p2d_pairs=[("a", "zz")])
        with self.assertRaises(ValueError):
            service.hardware_routes(hw, {"a": ["ghost-node:0"]})


class TestExport(unittest.TestCase):
    def test_export_formats_and_cleanup(self):
        with tempfile.TemporaryDirectory() as scratch, mock.patch.object(tempfile, "tempdir", scratch):
            for fmt, (media, _name) in service.EXPORT_MEDIA_TYPES.items():
                payload, got_media, filename = service.export(fmt, sim_body())
                with self.subTest(fmt=fmt):
                    self.assertTrue(payload)
                    self.assertEqual(got_media, media)
                    self.assertTrue(filename)
            payload, _, filename = service.export("csv", sim_body(), csv_table="summary")
            self.assertEqual(filename, "summary.csv")
            self.assertTrue(payload.startswith(b"point_index,"))
            self.assertEqual(list(Path(scratch).iterdir()), [])

    def test_meta(self):
        m = service.meta()
        self.assertIn("sglang_megamoe", {p["name"] for p in m["fusion_presets"]})
        self.assertIn("all_to_all", m["collective_kinds"])
        self.assertEqual(m["export_formats"], ["json", "csv", "perfetto", "xlsx", "html"])
        self.assertIn("calibrated", m["cost_modes"])


class TestCatalogue(unittest.TestCase):
    def test_allow_list(self):
        cat = ResourceCatalogue.scan()
        self.assertEqual(sorted(cat.schemas), ["cluster_hardware", "deployment", "simgraph", "workload"])
        self.assertIsNotNone(cat.sample_path("graphs", "mini_sparse_moe"))
        self.assertIsNotNone(cat.sample_path("graphs", "mini_sparse_moe.simgraph.json"))
        for kind, name in [("graphs", "../../pyproject"), ("agents", "agents.default"),
                           ("../schemas", "simgraph"), ("graphs", "/etc/passwd")]:
            self.assertIsNone(cat.sample_path(kind, name))
        self.assertIsNone(cat.schema_path("agents_config"))
        self.assertIsNone(cat.schema_path("../pyproject"))


if __name__ == "__main__":
    unittest.main()
