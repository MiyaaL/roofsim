"""HTTP-level tests for the M3-01 FastAPI app (FastAPI ``TestClient``, no network).

Skipped cleanly when ``fastapi`` / ``pydantic`` / ``httpx`` are not installed
(the stdlib CI step); the ``dev`` extra installs them for the pytest step.
"""

from __future__ import annotations

import copy
import csv
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from api_support import (  # noqa: E402
    API,
    HAS_SERVER,
    HAS_UVICORN,
    ROOT,
    SKIP_REASON,
    UVICORN_SKIP_REASON,
    base_args,
    cli_json_records,
    client,
    graph_path,
    load,
    sim_body,
)

GROUP = {"group_id": "qkv_attn", "member_node_ids": ["dec_qkv_proj", "dec_gqa_attn"]}


def assert_error(tc: unittest.TestCase, resp, status: int, etype: str | None = None) -> dict:
    tc.assertEqual(resp.status_code, status, resp.text)
    body = resp.json()
    tc.assertIn("error", body)
    tc.assertIsInstance(body["error"]["message"], str)
    if etype is not None:
        tc.assertEqual(body["error"]["type"], etype)
    tc.assertNotIn("Traceback", resp.text)
    return body["error"]


@unittest.skipUnless(HAS_SERVER, SKIP_REASON)
class TestMetaAndResources(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = client()

    def test_health(self):
        from roofsim import __version__

        self.assertEqual(self.c.get(f"{API}/health").json(), {"status": "ok", "version": __version__})

    def test_meta(self):
        m = self.c.get(f"{API}/meta").json()
        from roofsim.passes.fusion import list_fusion_presets

        self.assertEqual([p["name"] for p in m["fusion_presets"]], list_fusion_presets())
        for key in ("op_types", "collective_kinds", "dtypes", "export_formats", "cost_modes"):
            self.assertTrue(m[key], key)
        self.assertIn("fused_supernode", m["op_types"])

    def test_schemas(self):
        names = self.c.get(f"{API}/schemas").json()["schemas"]
        self.assertEqual(names, ["cluster_hardware", "deployment", "simgraph", "workload"])
        for name in names:
            r = self.c.get(f"{API}/schemas/{name}")
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json(), load(ROOT / "schemas" / f"{name}.schema.json"))
        self.assertEqual(self.c.get(f"{API}/schemas/simgraph.schema.json").status_code, 200)

    def test_samples(self):
        listing = self.c.get(f"{API}/samples").json()["samples"]
        self.assertEqual(sorted(listing), ["deployments", "graphs", "hardware", "workloads"])
        for kind, entries in listing.items():
            self.assertTrue(entries, kind)
            for e in entries:
                r = self.c.get(f"{API}/samples/{kind}/{e['name']}")
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json(), load(ROOT / "configs" / kind / e["file"]))

    def test_traversal_and_unknown_404(self):
        for url in (
            f"{API}/samples/graphs/..%2F..%2Fpyproject",
            f"{API}/samples/graphs/%2E%2E%2F%2E%2E%2FAGENTS",
            f"{API}/samples/..%2Fschemas/simgraph",
            f"{API}/samples/agents/agents.default",
            f"{API}/samples/graphs/nope",
            f"{API}/schemas/agents_config",
            f"{API}/schemas/..%2Fpyproject",
            f"{API}/schemas/%2Fetc%2Fpasswd",
            f"{API}/samples/graphs/../../../pyproject.toml",
            f"{API}/nope",
        ):
            with self.subTest(url=url):
                assert_error(self, self.c.get(url), 404)

    def test_root_pointer_without_static(self):
        with tempfile.TemporaryDirectory() as d:
            c = client(static_dir=Path(d) / "missing")
            body = c.get("/").json()
            self.assertEqual(body["docs"], "/api/docs")

    def test_openapi_lists_all_routes(self):
        doc = self.c.get(f"{API}/openapi.json").json()
        expected = {
            "/health", "/meta", "/schemas", "/schemas/{name}", "/samples", "/samples/{kind}/{name}",
            "/validate", "/hardware/routes", "/graph/lower", "/graph/patch/fuse",
            "/graph/patch/unfuse", "/graph/patch/apply", "/graph/expand", "/simulate", "/sweep", "/export/{fmt}",
        }
        self.assertEqual(set(doc["paths"]), {API + p for p in expected})
        self.assertEqual(self.c.get("/api/docs").status_code, 200)


@unittest.skipUnless(HAS_SERVER, SKIP_REASON)
class TestStaticAndCors(unittest.TestCase):
    def test_spa_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "index.html").write_text("<html>studio</html>", encoding="utf-8")
            (Path(d) / "assets").mkdir()
            (Path(d) / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
            secret = Path(d).parent / "roofsim-secret.txt"
            c = client(static_dir=d)
            self.assertIn("studio", c.get("/").text)
            self.assertIn("studio", c.get("/canvas/hardware").text)
            self.assertIn("console.log", c.get("/assets/app.js").text)
            self.assertNotIn(secret.name, c.get(f"/..%2F{secret.name}").text)
            self.assertEqual(c.get(f"{API}/health").status_code, 200)
            assert_error(self, c.get("/api/v1/does-not-exist"), 404)

    def test_cors_only_for_configured_origins(self):
        origin = "http://localhost:5173"
        plain = client()
        r = plain.get(f"{API}/health", headers={"Origin": origin})
        self.assertNotIn("access-control-allow-origin", r.headers)
        dev = client(cors_origins=[origin])
        r = dev.get(f"{API}/health", headers={"Origin": origin})
        self.assertEqual(r.headers.get("access-control-allow-origin"), origin)
        r = dev.get(f"{API}/health", headers={"Origin": "http://evil.example"})
        self.assertNotIn("access-control-allow-origin", r.headers)


@unittest.skipUnless(HAS_SERVER, SKIP_REASON)
class TestValidate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = client()

    def test_validate_matches_cli_on_configs(self):
        from cli_support import run_cli

        for path in sorted((ROOT / "configs").rglob("*.json")):
            doc = load(path)
            variants = [doc]
            bad = copy.deepcopy(doc)
            bad["schema_version"] = "0.0"
            variants.append(bad)
            with tempfile.TemporaryDirectory() as d:
                for i, v in enumerate(variants):
                    p = Path(d) / f"v{i}.json"
                    p.write_text(json.dumps(v), encoding="utf-8")
                    code, out, _ = run_cli(["validate", str(p)])
                    res = self.c.post(f"{API}/validate", json={"document": v}).json()
                    with self.subTest(file=path.name, variant=i):
                        self.assertEqual(res["valid"], code == 0, out)
                        self.assertIn(f"({res['kind']})", out)

    def test_validate_kind_and_422(self):
        r = self.c.post(f"{API}/validate", json={"kind": "workload", "document": load(graph_path())})
        self.assertFalse(r.json()["valid"])
        assert_error(self, self.c.post(f"{API}/validate", json={"document": [1]}), 422, "request_validation")
        assert_error(self, self.c.post(f"{API}/validate", json={"kind": "bogus", "document": {}}), 422)
        assert_error(self, self.c.post(f"{API}/validate", content=b"not json",
                                       headers={"content-type": "application/json"}), 422)


@unittest.skipUnless(HAS_SERVER, SKIP_REASON)
class TestGraphEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = client()
        cls.g = load(graph_path())
        cls.dep = sim_body()["deployment"]

    def test_lower_equals_lower_graph(self):
        from roofsim.ir.simgraph import SimGraph
        from roofsim.passes.pipeline import lower_graph

        r = self.c.post(f"{API}/graph/lower", json={"graph": self.g, "deployment": self.dep, "role": "decode"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["graph"], lower_graph(SimGraph.from_dict(self.g), self.dep, "decode").to_dict())
        r = self.c.post(f"{API}/graph/lower", json={"graph": self.g, "deployment": self.dep, "role": "ghost"})
        assert_error(self, r, 400)
        r = self.c.post(f"{API}/graph/lower", json={"graph": self.g, "deployment": self.dep})
        assert_error(self, r, 400)

    def test_fuse_unfuse_roundtrip_and_lower_equivalence(self):
        from roofsim.ir.simgraph import SimGraph
        from roofsim.passes.pipeline import lower_graph

        r = self.c.post(f"{API}/graph/patch/fuse", json={"graph": self.g, "group": GROUP})
        self.assertEqual(r.status_code, 200, r.text)
        fused = r.json()
        self.assertEqual(fused["graph_patch"]["fusion_groups"], [GROUP])
        node = next(n for n in fused["graph"]["nodes"] if n["node_id"] == "qkv_attn")
        self.assertEqual(node["op_type"], "fused_supernode")

        low = self.c.post(f"{API}/graph/lower", json={
            "graph": self.g, "deployment": self.dep, "role": "decode", "graph_patch": fused["graph_patch"],
        }).json()["graph"]
        ref = lower_graph(SimGraph.from_dict(self.g), self.dep, "decode", graph_patch=fused["graph_patch"])
        self.assertEqual(low, ref.to_dict())

        r = self.c.post(f"{API}/graph/patch/unfuse", json={
            "graph": fused["graph"], "graph_patch": fused["graph_patch"], "group_id": "qkv_attn",
        })
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["graph"], self.g)
        self.assertEqual(r.json()["graph_patch"]["fusion_groups"], [])

    def test_invalid_groups_400(self):
        for members in (["nope"], ["embed", "dec_input_norm"], ["dec_qkv_proj", "dec_o_proj"]):
            with self.subTest(members=members):
                r = self.c.post(f"{API}/graph/patch/fuse",
                                json={"graph": self.g, "group": {"group_id": "x", "member_node_ids": members}})
                assert_error(self, r, 400)
        fused = self.c.post(f"{API}/graph/patch/fuse", json={"graph": self.g, "group": GROUP}).json()
        r = self.c.post(f"{API}/graph/patch/fuse", json={
            "graph": fused["graph"], "graph_patch": fused["graph_patch"],
            "group": {"group_id": "y", "member_node_ids": ["dec_gqa_attn", "dec_o_proj"]},
        })
        assert_error(self, r, 400)
        r = self.c.post(f"{API}/graph/patch/fuse", json={
            "graph": self.g, "group": {"group_id": "x", "member_node_ids": ["embed"], "fusion_kind": "bad"},
        })
        assert_error(self, r, 400)
        r = self.c.post(f"{API}/graph/patch/fuse", json={"graph": self.g, "group": {"group_id": "x"}})
        assert_error(self, r, 422)
        r = self.c.post(f"{API}/graph/patch/unfuse", json={"graph": self.g, "group_id": "ghost"})
        assert_error(self, r, 400)

    def _preset_id(self) -> str:
        r = self.c.post(f"{API}/graph/patch/apply", json={"graph": self.g, "deployment": self.dep})
        self.assertEqual(r.status_code, 200, r.text)
        return next(n["node_id"] for n in r.json()["graph"]["nodes"] if n["op_type"] == "fused_supernode")

    def test_apply_equals_fuse_and_fusion_stage(self):
        from roofsim.ir.simgraph import SimGraph
        from roofsim.passes.fusion import FusionPass

        fused = self.c.post(f"{API}/graph/patch/fuse", json={"graph": self.g, "group": GROUP}).json()
        r = self.c.post(f"{API}/graph/patch/apply", json={"graph": self.g, "graph_patch": fused["graph_patch"]})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(set(r.json()), {"graph"})
        self.assertEqual(r.json()["graph"], fused["graph"])
        for patch in (None, fused["graph_patch"]):
            with self.subTest(patch=patch):
                r = self.c.post(f"{API}/graph/patch/apply",
                                json={"graph": self.g, "graph_patch": patch, "deployment": self.dep})
                self.assertEqual(r.status_code, 200, r.text)
                ref = FusionPass().run(SimGraph.from_dict(self.g), {"deployment": self.dep, "graph_patch": patch})
                self.assertEqual(r.json()["graph"], ref.to_dict())

    def test_apply_empty_patch(self):
        for body in ({"graph": self.g}, {"graph": self.g, "graph_patch": None},
                     {"graph": self.g, "graph_patch": {"fusion_groups": [], "unfuse": []}}):
            with self.subTest(body=list(body)):
                r = self.c.post(f"{API}/graph/patch/apply", json=body)
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(r.json()["graph"], self.g)

    def test_apply_unfuse_only_patch_and_deployment_required(self):
        pid = self._preset_id()
        r = self.c.post(f"{API}/graph/patch/apply",
                        json={"graph": self.g, "graph_patch": {"unfuse": [pid]}, "deployment": self.dep})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["graph"], self.g)
        reqs = {
            "apply": {"graph": self.g, "graph_patch": {"unfuse": [pid]}},
            "fuse": {"graph": self.g, "graph_patch": {"unfuse": [pid]}, "group": GROUP},
            "unfuse": {"graph": self.g, "group_id": pid},
        }
        for ep, body in reqs.items():
            with self.subTest(endpoint=ep):
                err = assert_error(self, self.c.post(f"{API}/graph/patch/{ep}", json=body), 400,
                                   "deployment_required")
                self.assertIn(pid, err["message"])
                self.assertIn("deployment", err["message"])
                self.assertEqual(err["details"], {"group_ids": [pid]})
        r = self.c.post(f"{API}/graph/patch/unfuse", json={"graph": self.g, "group_id": pid, "deployment": self.dep})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["graph_patch"]["unfuse"], [pid])

    def test_apply_errors(self):
        def post(body):
            return self.c.post(f"{API}/graph/patch/apply", json=body)

        for members in (["nope"], ["embed", "dec_input_norm"], ["dec_qkv_proj", "dec_o_proj"]):
            with self.subTest(members=members):
                assert_error(self, post({"graph": self.g, "graph_patch": {
                    "fusion_groups": [{"group_id": "x", "member_node_ids": members}]}}), 400)
        overlap = [GROUP, {"group_id": "y", "member_node_ids": ["dec_gqa_attn", "dec_o_proj"]}]
        assert_error(self, post({"graph": self.g, "graph_patch": {"fusion_groups": overlap}}), 400)
        bad = copy.deepcopy(self.dep)
        bad["fusions"]["preset"] = "no_such_preset"
        assert_error(self, post({"graph": self.g, "deployment": bad}), 400)
        bad = copy.deepcopy(self.dep)
        bad["fusions"]["graph_patch_path"] = "/etc/passwd"
        assert_error(self, post({"graph": self.g, "deployment": bad}), 400, "invalid_document")
        assert_error(self, post({"graph": self.g, "graph_patch": {"unfuse": ["ghost"]}, "deployment": self.dep}),
                     400, "domain_error")
        assert_error(self, post({"graph_patch": {}}), 422, "request_validation")
        assert_error(self, post({"graph": self.g, "group_id": "x"}), 422, "request_validation")
        assert_error(self, post({"graph": [1]}), 422, "request_validation")

    def test_expand(self):
        r = self.c.post(f"{API}/graph/expand", json={"graph": self.g})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["graph"]["layer_groups"], [])
        bad = copy.deepcopy(self.g)
        bad["graph_id"] = 1
        bad.pop("nodes")
        assert_error(self, self.c.post(f"{API}/graph/expand", json={"graph": bad}), 400, "invalid_document")

    def test_hardware_routes(self):
        hw = sim_body()["hardware"]
        bindings = {r: c["node_bindings"] for r, c in self.dep["roles"].items()}
        r = self.c.post(f"{API}/hardware/routes", json={"hardware": hw, "role_bindings": bindings})
        self.assertEqual(r.status_code, 200, r.text)
        out = r.json()
        self.assertEqual(out["roles"]["decode"]["n_ranks"], 4)
        self.assertEqual(out["p2d_routes"][0]["dst_role"], "decode")
        r = self.c.post(f"{API}/hardware/routes", json={"hardware": hw, "role_bindings": {"x": ["ghost:0"]}})
        assert_error(self, r, 400)
        r = self.c.post(f"{API}/hardware/routes", json={"hardware": hw, "role_bindings": {}})
        assert_error(self, r, 422)


@unittest.skipUnless(HAS_SERVER, SKIP_REASON)
class TestSimulateSweep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = client()

    def test_simulate_equals_cli_exactly(self):
        for name in ("mini_dense_gqa", "mini_sparse_moe", "mini_mla_sparse"):
            with self.subTest(graph=name):
                cli = cli_json_records(["simulate", *base_args(graph_path(name))])
                r = self.c.post(f"{API}/simulate", json=sim_body(name))
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(r.json()["records"], cli)
                ops = r.json()["ops"]
                self.assertTrue(all(o["bound_type"] in ("compute", "hbm", "comm", "launch") for o in ops))
                self.assertIn("tokens_per_s", r.json()["summary"][0])

    def test_simulate_with_bindings_and_patch_equals_engine(self):
        from roofsim.engine.sweep import select_scenarios, simulate_scenario
        from roofsim.exporters.json_export import to_document
        from roofsim.hardware.topology import ClusterTopology
        from roofsim.ir.simgraph import SimGraph

        patch = {"fusion_groups": [GROUP]}
        body = sim_body(scenario="decode_32k_bs16", bindings={"B": 8}, graph_patch=patch)
        r = self.c.post(f"{API}/simulate", json=body)
        self.assertEqual(r.status_code, 200, r.text)
        sc = select_scenarios(body["workload"], "decode_32k_bs16")[0]
        rec = simulate_scenario(
            SimGraph.from_dict(body["graph"]), ClusterTopology.from_dict(body["hardware"]),
            body["deployment"], sc, binds={"B": 8}, pricing=body["workload"].get("pricing"),
            graph_patch=patch,
        )
        self.assertEqual(r.json()["records"], json.loads(json.dumps(to_document([rec])["records"])))
        self.assertIn("qkv_attn", {o["node_id"] for o in r.json()["ops"]})
        self.assertEqual(r.json()["records"][0]["metrics"]["B"], 8)

    def test_sweep_equals_cli_exactly(self):
        argv = ["sweep", *base_args(), "--param", "batch_size_per_gpu=1,2", "--param", "roles.decode.ep=4,3"]
        cli = cli_json_records(argv)
        body = sim_body(params={"batch_size_per_gpu": [1, 2], "roles.decode.ep": [4, 3]})
        r = self.c.post(f"{API}/sweep", json=body)
        self.assertEqual(r.status_code, 200, r.text)
        out = r.json()
        self.assertEqual(out["records"], cli)
        self.assertEqual(out["n_points"], 8)
        self.assertEqual(out["n_ok"] + out["n_error"], 8)
        self.assertTrue(any(rec["status"] == "error" for rec in out["records"]))

    def test_sweep_cap(self):
        body = sim_body(params={"batch_size_per_gpu": list(range(1, 301))})
        err = assert_error(self, self.c.post(f"{API}/sweep", json=body), 422, "sweep_too_large")
        self.assertEqual(err["details"], {"n_points": 600, "max_points": 512})
        small = sim_body(params={"batch_size_per_gpu": [1, 2]}, max_points=3)
        assert_error(self, self.c.post(f"{API}/sweep", json=small), 422, "sweep_too_large")
        huge = sim_body(params={"batch_size_per_gpu": list(range(1, 301))}, max_points=10_000)
        assert_error(self, self.c.post(f"{API}/sweep", json=huge), 422)  # cannot raise the server cap
        capped = client(max_sweep_points=2)
        assert_error(self, capped.post(f"{API}/sweep", json=sim_body(params={"B": [1, 2]})), 422)

    def test_sweep_bad_param_400(self):
        assert_error(self, self.c.post(f"{API}/sweep", json=sim_body(params={"bogus": [1]})), 400, "usage_error")
        assert_error(self, self.c.post(f"{API}/sweep", json=sim_body(params={"B": [1.5]})), 422)

    def test_error_contract(self):
        assert_error(self, self.c.post(f"{API}/simulate", json=sim_body(scenario="nope")), 400, "usage_error")
        assert_error(self, self.c.post(f"{API}/simulate", json=sim_body(role="ghost")), 400, "usage_error")
        body = sim_body()
        body["graph"]["nodes"][0]["inputs"][0]["shape"] = ["QQ", "ZZ"]
        err = assert_error(self, self.c.post(f"{API}/simulate", json=body), 400, "unbound_symbols")
        self.assertEqual(err["details"]["symbols"], ["QQ", "ZZ"])
        body = sim_body()
        body["deployment"]["roles"]["decode"]["ep"] = 3
        assert_error(self, self.c.post(f"{API}/simulate", json=body), 400)
        body = sim_body()
        body["deployment"]["fusions"]["preset"] = "no_such_preset"
        err = assert_error(self, self.c.post(f"{API}/simulate", json=body), 400)
        self.assertIn("no_such_preset", err["message"])
        body = sim_body()
        body["hardware"]["schema_version"] = "7"
        assert_error(self, self.c.post(f"{API}/simulate", json=body), 400, "invalid_document")
        body = sim_body()
        del body["workload"]
        assert_error(self, self.c.post(f"{API}/simulate", json=body), 422, "request_validation")
        assert_error(self, self.c.post(f"{API}/simulate", json=sim_body(mode="fast")), 422)
        assert_error(self, self.c.post(f"{API}/simulate", json=sim_body(bindings={"B": "x"})), 422)
        assert_error(self, self.c.post(f"{API}/simulate", json=sim_body(unknown_field=1)), 422)

    def test_graph_patch_path_not_honoured(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "patch.json"
            p.write_text(json.dumps({"fusion_groups": [GROUP]}), encoding="utf-8")
            body = sim_body()
            body["deployment"]["fusions"]["graph_patch_path"] = str(p)
            with mock.patch("roofsim.passes.fusion.load_graph_patch") as loader:
                err = assert_error(self, self.c.post(f"{API}/simulate", json=body), 400, "invalid_document")
                lower = {"graph": body["graph"], "deployment": body["deployment"], "role": "decode"}
                assert_error(self, self.c.post(f"{API}/graph/lower", json=lower), 400)
                assert_error(self, self.c.post(f"{API}/export/json", json=body), 400)
                loader.assert_not_called()
            self.assertIn("graph_patch_path", err["message"])

    def test_oom_is_200(self):
        body = sim_body()
        for chip in body["hardware"]["chip_profiles"].values():
            chip["hbm"]["capacity_gb"] = 0.001
        r = self.c.post(f"{API}/simulate", json=body)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(all(rec["result"]["oom"] for rec in r.json()["records"]))

    def test_unexpected_error_is_generic_500(self):
        with mock.patch("roofsim.api.service.run_simulation", side_effect=RuntimeError("secret /etc/x")):
            err = assert_error(self, self.c.post(f"{API}/simulate", json=sim_body()), 500, "internal_error")
        self.assertNotIn("secret", err["message"])


@unittest.skipUnless(HAS_SERVER, SKIP_REASON)
class TestExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = client()

    def _export(self, fmt: str, body: dict, **params):
        r = self.c.post(f"{API}/export/{fmt}", json=body, params=params)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertTrue(r.content)
        self.assertIn("attachment; filename=", r.headers["content-disposition"])
        return r

    def test_each_format_well_formed_and_temp_cleaned(self):
        with tempfile.TemporaryDirectory() as scratch, mock.patch.object(tempfile, "tempdir", scratch):
            body = sim_body()
            r = self._export("json", body)
            self.assertTrue(r.headers["content-type"].startswith("application/json"))
            self.assertEqual(json.loads(r.content)["records"], self.c.post(f"{API}/simulate", json=body).json()["records"])
            r = self._export("csv", body)
            self.assertTrue(r.headers["content-type"].startswith("text/csv"))
            rows = list(csv.DictReader(io.StringIO(r.text)))
            self.assertTrue(rows and "bound_type" in rows[0])
            r = self._export("csv", body, csv_table="summary")
            self.assertIn('filename="summary.csv"', r.headers["content-disposition"])
            self.assertIn("step_ms", next(csv.reader(io.StringIO(r.text))))
            r = self._export("perfetto", body)
            self.assertIn("traceEvents", json.loads(r.content))
            r = self._export("xlsx", body)
            self.assertIn("spreadsheetml", r.headers["content-type"])
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                self.assertIsNone(z.testzip())
                self.assertIn("xl/workbook.xml", z.namelist())
            r = self._export("html", body)
            self.assertTrue(r.headers["content-type"].startswith("text/html"))
            self.assertIn("<html", r.text.lower())
            r = self._export("json", sim_body(params={"batch_size_per_gpu": [1, 2]}))
            self.assertEqual(len(json.loads(r.content)["records"]), 4)
            self.assertEqual(list(Path(scratch).iterdir()), [])

    def test_export_errors(self):
        assert_error(self, self.c.post(f"{API}/export/pdf", json=sim_body()), 404)
        assert_error(self, self.c.post(f"{API}/export/table", json=sim_body()), 404)
        assert_error(self, self.c.post(f"{API}/export/csv", json=sim_body(), params={"csv_table": "x"}), 422)
        assert_error(self, self.c.post(f"{API}/export/json", json=sim_body(scenario="nope")), 400)


class TestImportBoundary(unittest.TestCase):
    """Run in subprocesses so module blocking never leaks into this interpreter."""

    def _run(self, code: str, *argv: str) -> subprocess.CompletedProcess:
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        return subprocess.run([sys.executable, "-c", code, *argv], capture_output=True, text=True, env=env)

    def test_without_fastapi(self):
        code = (
            "import sys\n"
            "for m in ('fastapi', 'pydantic', 'uvicorn', 'starlette'): sys.modules[m] = None\n"
            "import roofsim, roofsim.api, roofsim.api.service, roofsim.api.documents\n"
            "assert not roofsim.api.server_available()\n"
            "try:\n"
            "    roofsim.api.create_app()\n"
            "except ImportError as exc:\n"
            "    assert 'pip install roofsim[server]' in str(exc), exc\n"
            "else:\n"
            "    raise SystemExit('create_app did not raise')\n"
            "from roofsim.cli import main\n"
            "assert main(['info']) == 0\n"
            "assert main(['serve']) == 2\n"
            "sys.exit(main(sys.argv[1:]))\n"
        )
        with tempfile.TemporaryDirectory() as d:
            proc = self._run(code, "simulate", *base_args(), "--format", "json", "--out", d)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("pip install roofsim[server]", proc.stderr)
            self.assertTrue((Path(d) / "results.json").is_file())

    @unittest.skipUnless(HAS_SERVER, SKIP_REASON)
    def test_no_torch_after_app_and_simulation(self):
        code = (
            "import sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from api_support import client, sim_body\n"
            "c = client()\n"
            "r = c.post('/api/v1/simulate', json=sim_body())\n"
            "assert r.status_code == 200, r.text\n"
            "r = c.post('/api/v1/export/xlsx', json=sim_body())\n"
            "assert r.status_code == 200, r.text\n"
            "assert 'torch' not in sys.modules, 'torch imported'\n"
        )
        proc = self._run(code, str(ROOT / "tests"))
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_serve_help(self):
        code = "import sys\nfrom roofsim.cli import main\nsys.exit(main(['serve', '--help']))\n"
        proc = self._run(code)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for flag in ("--host", "--port", "--static", "--dev"):
            self.assertIn(flag, proc.stdout)


class TestServeWithoutUvicorn(unittest.TestCase):
    """Dependency state (b): fastapi (+httpx) importable but ``uvicorn`` blocked (= the ``dev`` extra
    before uvicorn was added). Runs in a subprocess so the blocker never leaks into this interpreter."""

    def _run(self, code: str, *argv: str) -> subprocess.CompletedProcess:
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
        prelude = "import sys\nsys.modules['uvicorn'] = None\n"
        return subprocess.run([sys.executable, "-c", prelude + code, *argv], capture_output=True, text=True, env=env)

    def test_serve_without_uvicorn_exits_2_with_hint(self):
        code = "from roofsim.cli import main\nsys.exit(main(['serve']))\n"
        proc = self._run(code)
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("pip install roofsim[server]", proc.stderr)

    def test_serve_bad_static_checked_before_deps(self):
        code = "from roofsim.cli import main\nsys.exit(main(['serve', '--static', '/nonexistent-roofsim-dir']))\n"
        proc = self._run(code)
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("--static", proc.stderr)
        self.assertNotIn("pip install roofsim[server]", proc.stderr)

    def test_server_available_flags(self):
        code = (
            "import roofsim.api as a\n"
            "assert not a.server_available(require_uvicorn=True)\n"
        )
        proc = self._run(code)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    @unittest.skipUnless(HAS_SERVER, SKIP_REASON)
    def test_app_works_without_uvicorn(self):
        code = (
            "sys.path.insert(0, sys.argv[1])\n"
            "from api_support import client, sim_body\n"
            "c = client()\n"
            "assert c.get('/api/v1/health').status_code == 200\n"
            "r = c.post('/api/v1/simulate', json=sim_body())\n"
            "assert r.status_code == 200, r.text\n"
            "assert sys.modules.get('uvicorn') is None\n"
        )
        proc = self._run(code, str(ROOT / "tests"))
        self.assertEqual(proc.returncode, 0, proc.stderr)


class TestServeBadStatic(unittest.TestCase):
    def test_serve_bad_static(self):
        """``--static`` validation needs no server deps: same result in every dependency state."""
        from cli_support import run_cli

        code, _, err = run_cli(["serve", "--static", "/nonexistent-roofsim-dir"])
        self.assertEqual(code, 2)
        self.assertIn("--static", err)


@unittest.skipUnless(HAS_UVICORN, UVICORN_SKIP_REASON)
class TestServeCommand(unittest.TestCase):
    def test_serve_wires_uvicorn(self):
        from roofsim.cli import main

        with mock.patch("uvicorn.run") as run:
            self.assertEqual(main(["serve", "--dev", "--port", "8123"]), 0)
        app = run.call_args.args[0]
        self.assertEqual(run.call_args.kwargs["host"], "127.0.0.1")
        self.assertEqual(run.call_args.kwargs["port"], 8123)
        from fastapi.testclient import TestClient

        r = TestClient(app).get("/api/v1/health", headers={"Origin": "http://localhost:5173"})
        self.assertEqual(r.headers.get("access-control-allow-origin"), "http://localhost:5173")

    def test_serve_static_dir_mounted(self):
        from roofsim.cli import main

        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "index.html").write_text("<html>roofsim</html>")
            with mock.patch("uvicorn.run") as run:
                self.assertEqual(main(["serve", "--static", d]), 0)
            from fastapi.testclient import TestClient

            r = TestClient(run.call_args.args[0]).get("/")
            self.assertEqual(r.status_code, 200)
            self.assertIn("roofsim", r.text)

if __name__ == "__main__":
    unittest.main()
