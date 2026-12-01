"""Issue #66: framework- and recipe-specific schema enums are open, constrained strings.

Covers the four opened fields (``deployment.runtime``, ``simgraph.source_frontend``,
``nodes[].compute_dtype``, ``chip_profiles.*.precision_capabilities.*``), the generic
``dequant_to_<dtype>`` / ``emulated_<dtype>`` parsing in
:meth:`ClusterTopology.resolve_precision`, the roofline cost of such chips, the
``<framework>_runtime_hook`` source frontend, and ``roofsim validate`` / ``/validate``.
Schema checks need ``jsonschema`` (dev extra) and skip without it.
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "src"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from roofsim.cost.roofline import RooflineCostModel  # noqa: E402
from roofsim.hardware.topology import ClusterTopology  # noqa: E402
from roofsim.ir.simgraph import OpType, SimGraph, SimNode, TensorMeta  # noqa: E402

SCHEMAS = ROOT / "schemas"
CONFIGS = ROOT / "configs"

try:
    import jsonschema
except ImportError:  # pragma: no cover - optional dev dependency
    jsonschema = None

needs_jsonschema = unittest.skipIf(jsonschema is None, "jsonschema not installed")


def _schema(name: str) -> dict:
    return json.loads((SCHEMAS / f"{name}.schema.json").read_text(encoding="utf-8"))


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _kind(doc: dict) -> str | None:
    if "cluster_id" in doc and "chip_profiles" in doc:
        return "cluster_hardware"
    if "graph_id" in doc and "nodes" in doc and "edges" in doc:
        return "simgraph"
    if "deployment_id" in doc and "roles" in doc:
        return "deployment"
    if "workload_id" in doc and "scenarios" in doc:
        return "workload"
    return None


def _errors(schema: dict, doc: dict) -> list[str]:
    validator = jsonschema.Draft202012Validator(schema)
    return [e.message for e in validator.iter_errors(doc)]


SAMPLE_GRAPH = CONFIGS / "graphs" / "mini_dense_gqa.simgraph.json"
SAMPLE_DEPLOYMENT = CONFIGS / "deployments" / "pd_dep4_megamoe.json"
SAMPLE_HARDWARE = CONFIGS / "hardware" / "cluster_b300_single_node.json"

MALFORMED = ("VLLM", "fp 8", "", "1abc", "-x", "_x")


@needs_jsonschema
class TestBundledDocumentsStillValidate(unittest.TestCase):
    def test_every_bundled_config_validates(self) -> None:
        schemas = {k: _schema(k) for k in ("simgraph", "cluster_hardware", "deployment", "workload")}
        checked = 0
        for path in sorted(CONFIGS.rglob("*.json")):
            doc = _load(path)
            kind = _kind(doc) if isinstance(doc, dict) else None
            if kind is None:
                continue
            with self.subTest(file=str(path.relative_to(ROOT))):
                self.assertEqual(_errors(schemas[kind], doc), [])
            checked += 1
        self.assertGreaterEqual(checked, 8)

    def test_every_fixture_generated_graph_validates(self) -> None:
        import fixtures.models as models

        schema = _schema("simgraph")
        for name, graph in models.build_all_simgraphs().items():
            for variant in (graph, graph.expand_layer_groups()):
                with self.subTest(model=name):
                    self.assertEqual(_errors(schema, variant.to_dict()), [])


@needs_jsonschema
class TestOpenedFields(unittest.TestCase):
    def _check(self, schema: dict, doc: dict, setter, value: str, valid: bool) -> None:
        d = copy.deepcopy(doc)
        setter(d, value)
        errs = _errors(schema, d)
        with self.subTest(value=value):
            if valid:
                self.assertEqual(errs, [])
            else:
                self.assertTrue(errs, f"{value!r} unexpectedly accepted")

    def test_runtime(self) -> None:
        schema, doc = _schema("deployment"), _load(SAMPLE_DEPLOYMENT)

        def setter(d, v):
            d["runtime"] = v

        for v in ("sglang", "vllm", "trtllm", "generic", "mlc", "my-runtime.v2", "llama_cpp"):
            self._check(schema, doc, setter, v, True)
        for v in MALFORMED:
            self._check(schema, doc, setter, v, False)

    def test_source_frontend(self) -> None:
        schema, doc = _schema("simgraph"), _load(SAMPLE_GRAPH)

        def setter(d, v):
            d["source_frontend"] = v

        for v in ("torch_fx_fake", "vllm_runtime_hook", "sglang_runtime_hook", "declarative_spec",
                  "gui_edited", "onnx_import", "mlc_runtime_hook"):
            self._check(schema, doc, setter, v, True)
        for v in MALFORMED:
            self._check(schema, doc, setter, v, False)

    def test_compute_dtype(self) -> None:
        schema, doc = _schema("simgraph"), _load(SAMPLE_GRAPH)

        def setter(d, v):
            d["nodes"][0]["compute_dtype"] = v

        for v in ("fp4", "fp8", "bf16", "fp16", "fp32", "int8", "none", "fp6", "int4", "mxfp8"):
            self._check(schema, doc, setter, v, True)
        for v in (*MALFORMED, "fp8.e4m3", "fp-8"):
            self._check(schema, doc, setter, v, False)

    def test_precision_capabilities(self) -> None:
        schema, doc = _schema("cluster_hardware"), _load(SAMPLE_HARDWARE)
        chip = next(iter(doc["chip_profiles"]))

        def setter(d, v):
            d["chip_profiles"][chip]["precision_capabilities"]["fp6"] = v

        for v in ("native", "unsupported", "dequant_to_fp8", "dequant_to_bf16", "dequant_to_fp16",
                  "emulated_fp8", "emulated_mxfp8"):
            self._check(schema, doc, setter, v, True)
        for v in (*MALFORMED, "dequant_to", "dequant_to_", "emulated", "emulated_", "Native", "dequant_to_FP8",
                  "quant_to_fp8"):
            self._check(schema, doc, setter, v, False)

    def test_examples_keep_todays_values(self) -> None:
        dep = _schema("deployment")["properties"]["runtime"]
        sg = _schema("simgraph")
        node = sg["properties"]["nodes"]["items"]["properties"]["compute_dtype"]
        caps = _schema("cluster_hardware")["properties"]["chip_profiles"]["additionalProperties"][
            "properties"]["precision_capabilities"]["additionalProperties"]
        self.assertEqual(dep["examples"], ["sglang", "vllm", "trtllm", "generic"])
        self.assertEqual(sg["properties"]["source_frontend"]["examples"],
                         ["torch_fx_fake", "vllm_runtime_hook", "sglang_runtime_hook",
                          "declarative_spec", "gui_edited"])
        self.assertEqual(node["examples"], ["fp4", "fp8", "bf16", "fp16", "fp32", "int8", "none"])
        self.assertEqual(caps["examples"], ["native", "dequant_to_fp8", "dequant_to_bf16", "unsupported"])
        for field in (dep, sg["properties"]["source_frontend"], node, caps):
            self.assertNotIn("enum", field)


def _topology(caps: dict[str, str], pflops: dict[str, float] | None = None) -> ClusterTopology:
    return ClusterTopology.from_dict({
        "schema_version": "0.1",
        "cluster_id": "open-enum-test",
        "chip_profiles": {
            "Z": {
                "compute_pflops": pflops or {"fp16": 1.0, "bf16": 1.0, "fp8": 2.0},
                "precision_capabilities": caps,
                "hbm": {"capacity_gb": 80.0, "bandwidth_tbps": 3.0},
            }
        },
        "node_profiles": {},
        "cluster_nodes": [],
        "cluster_links": [],
    })


class TestResolvePrecisionGeneric(unittest.TestCase):
    def test_dequant_to_any_compute_dtype(self) -> None:
        res = _topology({"fp6": "dequant_to_fp16"}).resolve_precision("Z", "fp6")
        self.assertEqual(res.effective_compute_dtype, "fp16")
        self.assertEqual(res.compute_pflops, 1.0)
        self.assertTrue(res.requires_dequant)
        self.assertFalse(res.emulated)
        self.assertEqual(res.capability, "dequant_to_fp16")

    def test_todays_dequant_values_unchanged(self) -> None:
        topo = _topology({"fp4": "dequant_to_fp8", "int4": "dequant_to_bf16"})
        fp4 = topo.resolve_precision("Z", "fp4")
        self.assertEqual((fp4.effective_compute_dtype, fp4.compute_pflops, fp4.requires_dequant, fp4.emulated),
                         ("fp8", 2.0, True, False))
        int4 = topo.resolve_precision("Z", "int4")
        self.assertEqual((int4.effective_compute_dtype, int4.compute_pflops, int4.requires_dequant),
                         ("bf16", 1.0, True))

    def test_native_and_legacy_unchanged(self) -> None:
        topo = _topology({"fp8": "native"})
        res = topo.resolve_precision("Z", "fp8")
        self.assertEqual((res.effective_compute_dtype, res.requires_dequant, res.emulated), ("fp8", False, False))
        legacy = topo.resolve_precision("Z", "bf16")  # no capability entry, positive peak
        self.assertEqual((legacy.capability, legacy.requires_dequant, legacy.emulated), ("native", False, False))

    def test_emulated(self) -> None:
        res = _topology({"mxfp8": "emulated_fp8"}).resolve_precision("Z", "mxfp8")
        self.assertEqual(res.effective_compute_dtype, "fp8")
        self.assertEqual(res.compute_pflops, 2.0)
        self.assertTrue(res.emulated)
        self.assertFalse(res.requires_dequant)

    def test_unknown_target_dtype_names_chip_and_dtype(self) -> None:
        for cap, target in (("dequant_to_fp6", "fp6"), ("emulated_tf32", "tf32")):
            with self.subTest(cap=cap), self.assertRaises(ValueError) as ctx:
                _topology({"int4": cap}).resolve_precision("Z", "int4")
            self.assertIn("'Z'", str(ctx.exception))
            self.assertIn(f"'{target}'", str(ctx.exception))

    def test_malformed_and_unsupported_capabilities_raise(self) -> None:
        for cap in ("dequant_to_", "emulated_", "bogus", "unsupported"):
            with self.subTest(cap=cap), self.assertRaises(ValueError) as ctx:
                _topology({"fp6": cap}).resolve_precision("Z", "fp6")
            self.assertIn("'Z'", str(ctx.exception))

    def test_dtype_without_peak_or_capability_is_clear_error(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            _topology({}).resolve_precision("Z", "fp6")
        self.assertIn("'Z'", str(ctx.exception))
        self.assertIn("'fp6'", str(ctx.exception))


def _gemm(compute_dtype: str, rows: int = 4096, k: int = 4096, n: int = 4096) -> SimNode:
    return SimNode(
        node_id="gemm",
        op_type=OpType.GEMM,
        inputs=[TensorMeta("x", [rows, k], "bf16")],
        weights=[TensorMeta("w", [k, n], "bf16")],
        outputs=[TensorMeta("y", [rows, n], "bf16")],
        compute_dtype=compute_dtype,
    )


class TestRooflineWithOpenCapabilities(unittest.TestCase):
    def test_fp6_gemm_billed_at_fp16_peak(self) -> None:
        topo = _topology({"fp6": "dequant_to_fp16", "fp16": "native"}, {"fp16": 1.0, "fp8": 2.0})
        r = RooflineCostModel(topo, "Z").cost_node(_gemm("fp6"))
        self.assertTrue(r.requires_dequant)
        self.assertEqual(r.compute_dtype, "fp6")
        self.assertEqual(r.effective_compute_dtype, "fp16")
        ref = RooflineCostModel(topo, "Z").cost_node(_gemm("fp16"))
        self.assertAlmostEqual(r.t_compute_ms, ref.t_compute_ms, delta=1e-15)
        self.assertAlmostEqual(r.t_compute_ms, r.flops / 1.0e15 * 1e3, delta=1e-12)

    def test_emulated_fp8_billed_at_fp8_peak(self) -> None:
        topo = _topology({"mxfp8": "emulated_fp8"}, {"fp8": 2.0, "bf16": 1.0})
        model = RooflineCostModel(topo, "Z")
        r = model.cost_node(_gemm("mxfp8"))
        self.assertFalse(r.requires_dequant)
        self.assertEqual(r.effective_compute_dtype, "fp8")
        self.assertAlmostEqual(r.t_compute_ms, r.flops / 2.0e15 * 1e3, delta=1e-12)
        self.assertTrue(topo.resolve_precision("Z", "mxfp8").emulated)

    def test_unknown_compute_dtype_is_value_error_not_crash(self) -> None:
        topo = _topology({}, {"bf16": 1.0})
        with self.assertRaises(ValueError) as ctx:
            RooflineCostModel(topo, "Z").cost_node(_gemm("fp6"))
        self.assertIn("fp6", str(ctx.exception))


class TestRuntimeHookSourceFrontend(unittest.TestCase):
    def test_source_frontend_is_framework_runtime_hook(self) -> None:
        from roofsim.frontends.runtime_hook import _source_frontend

        self.assertEqual(_source_frontend("vllm"), "vllm_runtime_hook")
        self.assertEqual(_source_frontend("sglang"), "sglang_runtime_hook")
        self.assertEqual(_source_frontend("mlc"), "mlc_runtime_hook")

    def test_manifest_of_unknown_framework_has_no_fallback(self) -> None:
        from roofsim.frontends.runtime_hook import RoofSimCaptureBackend

        with tempfile.TemporaryDirectory() as d:
            backend = RoofSimCaptureBackend(d, framework="mlc")
            backend._record({"index": 0, "status": "failed", "file": None})
            manifest = _load(Path(d) / "manifest.json")
        self.assertEqual(manifest["source_frontend"], "mlc_runtime_hook")

    @needs_jsonschema
    def test_unknown_framework_graph_validates(self) -> None:
        g = SimGraph.from_dict(_load(SAMPLE_GRAPH))
        g.source_frontend = "mlc_runtime_hook"
        self.assertEqual(_errors(_schema("simgraph"), g.to_dict()), [])


class TestValidateAcceptsNewValues(unittest.TestCase):
    def _variants(self) -> list[tuple[str, dict]]:
        dep = _load(SAMPLE_DEPLOYMENT)
        dep["runtime"] = "mlc"
        graph = _load(SAMPLE_GRAPH)
        graph["source_frontend"] = "onnx_import"
        graph["nodes"][0]["compute_dtype"] = "fp6"
        hw = _load(SAMPLE_HARDWARE)
        chip = next(iter(hw["chip_profiles"]))
        hw["chip_profiles"][chip]["precision_capabilities"].update(
            {"fp6": "dequant_to_fp16", "mxfp8": "emulated_fp8"})
        return [("deployment", dep), ("simgraph", graph), ("cluster_hardware", hw)]

    def test_cli_validate(self) -> None:
        from cli_support import run_cli

        with tempfile.TemporaryDirectory() as d:
            for kind, doc in self._variants():
                p = Path(d) / f"{kind}.json"
                p.write_text(json.dumps(doc), encoding="utf-8")
                code, out, _ = run_cli(["validate", str(p)])
                with self.subTest(kind=kind):
                    self.assertEqual(code, 0, out)
                    self.assertIn(f"({kind})", out)

    def test_api_validate(self) -> None:
        from api_support import API, HAS_SERVER, SKIP_REASON, client

        if not HAS_SERVER:
            self.skipTest(SKIP_REASON)
        c = client()
        for kind, doc in self._variants():
            res = c.post(f"{API}/validate", json={"kind": kind, "document": doc}).json()
            with self.subTest(kind=kind):
                self.assertEqual(res, {"kind": kind, "valid": True, "errors": []})


if __name__ == "__main__":
    unittest.main()
