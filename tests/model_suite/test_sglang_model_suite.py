"""SGLang production model compatibility suite (Milestone M4-01, Issue #34).

For every family in ``configs/model_suite/sglang.json``: build the SGLang
model from a reduced HuggingFace config on the meta device (no weights, no
GPU), capture one prefill and one decode step with
``roofsim.frontends.fx_capture.capture_fx`` and assert:

* ``validate() == []`` and ``.simgraph.json`` round-trip;
* zero unmapped ops (or every one listed in the manifest allow-list);
* expected primitives: attention kind / heads with a declared KV cache, MoE
  router + experts, norms, lm_head; vision prefix for VLMs;
* layer folding finds the repeated decoder blocks (``repeat == num_layers``),
  folded and unfolded op multisets / weight bytes match, and weight bytes
  account for every parameter byte;
* the graph lowers under every fusion preset and TP / EP / P-D deployment and
  ``simulate_step`` runs for prefill and decode on B300 and H200;
* scaling check: reduced and full-size captures are structurally identical;
* cross-framework consistency against the committed SGLang reference summary
  (``cross_framework.py``; Issue #58).

Captures run in subprocesses (``run_capture.py``; SGLang reads platform flags
at import time) in parallel, once per test session.  The suite skips cleanly
when torch or sglang is missing (GitHub CI).  Set ``ROOFSIM_SGLANG_SUITE_REPORT``
to a path to also write the JSON coverage report used by ``docs/MODEL_SUITE.md``.
The vLLM suite (``test_vllm_model_suite.py``) reuses :class:`ModelSuiteMixin`.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for _p in (str(ROOT / "src"), str(ROOT / "tests"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import checks  # noqa: E402
import cross_framework  # noqa: E402
import manifest  # noqa: E402

from roofsim.ir.simgraph import SimGraph  # noqa: E402

HAS_STACK = all(importlib.util.find_spec(m) is not None for m in ("torch", "sglang"))
SKIP_REASON = "torch + sglang not installed (SGLang model suite runs only where both are importable)"
CAPTURE_TIMEOUT_S = int(os.environ.get("ROOFSIM_MODEL_SUITE_TIMEOUT", "900"))

_CACHE: dict[str, object] = {}


def capture_all(framework: str) -> tuple[dict, dict]:
    """Capture every family + the scaling check (parallel subprocesses, cached per framework)."""
    if framework in _CACHE:
        return _CACHE[framework]  # type: ignore[return-value]
    doc = manifest.load(framework)
    out = Path(tempfile.mkdtemp(prefix=f"roofsim-{framework}-suite-"))
    script = str(HERE / "run_capture.py")
    jobs = [[sys.executable, script, "--framework", framework, "--family", fid, "--out", str(out)]
            for fid in manifest.family_ids(doc)]
    jobs.append([sys.executable, script, "--framework", framework, "--scaling", "--out", str(out)])
    procs = [subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
             for cmd in jobs]
    logs = []
    for proc in procs:
        try:
            stdout, _ = proc.communicate(timeout=CAPTURE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, _ = proc.communicate()
        logs.append(stdout.decode(errors="replace")[-4000:])
    results = {}
    for fid in manifest.family_ids(doc):
        path = out / f"{fid}.capture.json"
        results[fid] = json.loads(path.read_text()) if path.exists() else {
            "error": "capture subprocess produced no output", "traceback": "\n".join(logs)}
    spath = out / "scaling.json"
    scaling = json.loads(spath.read_text()) if spath.exists() else {"error": "no scaling output"}
    _CACHE[framework] = (results, scaling)
    return results, scaling


class ModelSuiteMixin:
    """Assertions shared by the SGLang and vLLM suites (``FRAMEWORK`` selects the manifest)."""

    FRAMEWORK = ""
    maxDiff = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.doc = manifest.load(cls.FRAMEWORK)
        cls.results, cls.scaling = capture_all(cls.FRAMEWORK)

    def _phases(self, fid: str):
        res = self.results[fid]
        if "error" in res:
            self.fail(f"{fid}: capture failed: {res['error']}\n{res.get('traceback', '')[-3000:]}")
        for phase, entry in res["phases"].items():
            yield phase, entry, SimGraph.from_dict(entry["graph"]), SimGraph.from_dict(entry["unfolded_graph"])

    def test_manifest_is_valid(self) -> None:
        self.assertEqual(manifest.validate(self.doc), [])

    def test_every_family_captures_both_phases(self) -> None:
        for fam in self.doc["families"]:
            with self.subTest(family=fam["id"]):
                res = self.results[fam["id"]]
                self.assertNotIn("error", res, res.get("traceback", "")[-3000:])
                self.assertEqual(sorted(res["phases"]), sorted(self.doc["capture"]["phases"]))
                self.assertEqual(res["model_class"], fam["model_class"])

    def test_validate_and_roundtrip(self) -> None:
        for fam in self.doc["families"]:
            for phase, _, graph, unfolded in self._phases(fam["id"]):
                with self.subTest(family=fam["id"], phase=phase):
                    self.assertEqual(checks.check_validate_roundtrip(graph), [])
                    self.assertEqual(checks.check_validate_roundtrip(unfolded), [])
                    self.assertEqual(sorted(graph.symbolic_dims), ["B", "S_ctx", "S_new"])
                    self.assertEqual(graph.source_frontend, "torch_fx_fake")

    def test_no_unexplained_unmapped_ops(self) -> None:
        for fam in self.doc["families"]:
            for phase, entry, _, _ in self._phases(fam["id"]):
                with self.subTest(family=fam["id"], phase=phase):
                    self.assertEqual(checks.check_unmapped(entry["report"], fam["unmapped_allow_list"]), [])

    def test_expected_primitives(self) -> None:
        for fam in self.doc["families"]:
            for phase, _, graph, _ in self._phases(fam["id"]):
                with self.subTest(family=fam["id"], phase=phase):
                    errors = checks.check_primitives(graph, fam["expected"], phase)
                    errors += checks.check_vision_prefix(graph, fam["expected"], phase)
                    self.assertEqual(errors, [])

    def test_layer_folding(self) -> None:
        for fam in self.doc["families"]:
            exp = fam["expected"]
            for phase, _, graph, unfolded in self._phases(fam["id"]):
                with self.subTest(family=fam["id"], phase=phase):
                    self.assertEqual(checks.check_folding(
                        graph, unfolded, exp["num_layers"], exp.get("layer_period", 1),
                        exp.get("repeated_layers")), [])

    def test_weight_bytes_match_parameters(self) -> None:
        for fam in self.doc["families"]:
            param_bytes = self.results[fam["id"]].get("param_bytes", 0)
            for phase, entry, graph, unfolded in self._phases(fam["id"]):
                with self.subTest(family=fam["id"], phase=phase):
                    self.assertEqual(checks.check_weights(graph, unfolded, entry["report"], param_bytes), [])

    def test_lower_and_simulate_matrix(self) -> None:
        import simulation

        sim = self.doc["simulation"]
        for fam in self.doc["families"]:
            for phase, _, graph, _ in self._phases(fam["id"]):
                with self.subTest(family=fam["id"], phase=phase):
                    results, errors = simulation.simulate_matrix(graph, phase, sim)
                    expected_cells = len(sim["presets"]) * len(sim["strategies"]) * len(sim["chips"])
                    self.assertEqual(errors, [])
                    self.assertEqual(len(results), expected_cells)
                    self.assertEqual(simulation.check_simulation_semantics(results, phase, fam["expected"], sim), [])
                    self.assertEqual(simulation.check_context_sensitivity(graph, phase, sim), [])

    def test_reduced_config_is_faithful_stand_in(self) -> None:
        spec = self.doc["scaling_check"]
        if "error" in self.scaling:
            self.fail(f"scaling capture failed: {self.scaling['error']}\n{self.scaling.get('traceback', '')[-3000:]}")
        reduced_layers = spec["reduced_config_overrides"]["num_hidden_layers"]
        full_layers = spec["full_config_overrides"]["num_hidden_layers"]
        for phase in self.doc["capture"]["phases"]:
            with self.subTest(phase=phase):
                reduced = SimGraph.from_dict(self.scaling["reduced"]["phases"][phase]["graph"])
                full = SimGraph.from_dict(self.scaling["full"]["phases"][phase]["graph"])
                self.assertEqual(checks.check_scaling(reduced, full, reduced_layers, full_layers), [])

    def test_cross_framework_consistency(self) -> None:
        """Same reduced config, same structure as the committed SGLang reference (Issue #58).

        The SGLang suite asserts the reference is current; other frameworks must
        match it (weight bytes read per step, primitive counts, folded repeats).
        Registered-parameter byte differences are explained in docs/MODEL_SUITE.md.
        """
        reference = cross_framework.load_summaries(cross_framework.SGLANG_REFERENCE)
        for fam in self.doc["families"]:
            fid = fam["id"]
            if fid not in reference:
                continue
            with self.subTest(family=fid):
                mine = cross_framework.summarize(self.results[fid])
                if self.FRAMEWORK == "sglang":
                    self.assertEqual(mine, reference[fid], "regenerate sglang_reference_summary.json "
                                     "(see tests/model_suite/cross_framework.py)")
                else:
                    self.assertEqual(cross_framework.compare(reference[fid], mine, ("sglang", self.FRAMEWORK)), [])

    @classmethod
    def tearDownClass(cls) -> None:
        path = os.environ.get(f"ROOFSIM_{cls.FRAMEWORK.upper()}_SUITE_REPORT")
        if path and hasattr(cls, "results"):
            rows = [checks.coverage_row(f, cls.results[f["id"]]) for f in cls.doc["families"]]
            Path(path).write_text(checks.dumps({"framework": cls.FRAMEWORK, "families": rows}), encoding="utf-8")


@unittest.skipUnless(HAS_STACK, SKIP_REASON)
class SGLangModelSuiteTest(ModelSuiteMixin, unittest.TestCase):
    FRAMEWORK = "sglang"


if __name__ == "__main__":
    unittest.main()
