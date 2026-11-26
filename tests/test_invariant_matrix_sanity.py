"""Simulation-level invariant matrix: sanity, coverage accounting, CLI parity (#33).

Runs the full cross product

    4 models x 4 chips x {TP, EP, P-D, colocated tp=1} x {prefill, decode}
             x 4 fusion presets x {roofline_ideal, calibrated}

through the public entry points (``lower_graph``, ``simulate_step``,
``L1StepCostOracle``, ``roofsim simulate``) and checks invariant 1 (sanity) and
invariant 10 (CLI parity).  The other invariants live in
``test_invariant_matrix_hardware.py`` / ``test_invariant_matrix_parallelism.py``.
Pure standard library; the whole matrix stays well under 60 s.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "src"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cli_support import run_cli  # noqa: E402
from fixtures import invariant_matrix as im  # noqa: E402
from roofsim.cost.roofline import BOUND_TYPES, CostModelConfig  # noqa: E402
from roofsim.engine.dag_scheduler import StepSimulationResult, simulate_step  # noqa: E402
from roofsim.exporters.json_export import from_document, to_document  # noqa: E402
from roofsim.passes.pipeline import lower_graph  # noqa: E402

REL = 1e-9
RUNTIME_BUDGET_S = 60.0


def _close(a: float, b: float, rel: float = REL) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=1e-15)


def _result_dict(result: StepSimulationResult) -> dict:
    """JSON-normalised ``asdict`` (what the JSON exporter writes)."""
    return json.loads(json.dumps(dataclasses.asdict(result), allow_nan=True))


class TestSimulationMatrixSanity(unittest.TestCase):
    """Invariant 1: every point of the full cross product lowers and simulates sanely."""

    @classmethod
    def setUpClass(cls) -> None:
        t0 = time.perf_counter()
        cls.tracker = im.CoverageTracker()
        cls.results: dict[tuple, StepSimulationResult] = {}
        cls.expanded: dict[tuple, StepSimulationResult] = {}
        cls.errors: dict[tuple, str] = {}
        cls.lower_errors: dict[tuple, str] = {}
        for model, chip, strategy, phase, preset in itertools.product(
            im.MODELS, im.CHIPS, im.STRATEGIES, im.PHASES, im.PRESETS
        ):
            try:
                lowered = lower_graph(
                    im.graph(model),
                    im.strategy_deployment(strategy, preset),
                    im.role_for(strategy, phase),
                    bindings=im.bindings_for(model, phase),
                    topology=im.chip_topology(chip),
                )
                problems = lowered.validate()
                if problems:
                    cls.lower_errors[(model, chip, strategy, phase, preset)] = "; ".join(problems)
            except Exception as exc:  # noqa: BLE001 - every failure is reported per point
                cls.lower_errors[(model, chip, strategy, phase, preset)] = repr(exc)
            for mode in im.MODES:
                key = (model, chip, strategy, phase, preset, mode)
                try:
                    cls.results[key] = im.simulate_cell(model, chip, strategy, phase, preset=preset, mode=mode)
                    cls.expanded[key] = im.simulate_cell(
                        model, chip, strategy, phase, preset=preset, mode=mode, evaluation="expanded"
                    )
                except Exception as exc:  # noqa: BLE001
                    cls.errors[key] = repr(exc)
                    continue
                cls.tracker.record(*key)
        cls.elapsed_s = time.perf_counter() - t0
        notes = {
            m: "(declares KV cache)" if im.declares_kv_cache(im.graph(m)) else "(no KV cache, #38)"
            for m in im.MODELS
        }
        print(
            f"\n[invariant-matrix] {len(cls.results)} points simulated "
            f"(+{len(cls.expanded)} expanded) in {cls.elapsed_s:.1f}s\n"
            + cls.tracker.render_table(notes),
            file=sys.stderr,
        )

    # -- coverage accounting ----------------------------------------------
    def test_full_cross_product_is_exercised(self) -> None:
        """Every (model, chip, strategy, phase) cell and every preset x mode point ran."""
        expected = (
            len(im.MODELS) * len(im.CHIPS) * len(im.STRATEGIES)
            * len(im.PHASES) * len(im.PRESETS) * len(im.MODES)
        )
        self.assertEqual(len(list(im.full_cross_product())), expected)
        self.assertEqual(self.tracker.validate(), [])
        self.assertEqual(len(self.results), expected)

    def test_coverage_omission_is_detected(self) -> None:
        """Dropping any single axis value must be reported (no silent coverage holes)."""
        probes = [
            (im.MODELS[-1],),
            (im.MODELS[0], im.CHIPS[-1]),
            (im.MODELS[1], im.CHIPS[0], "P-D"),
            (im.MODELS[2], im.CHIPS[1], "EP", "decode"),
        ]
        for prefix in probes:
            with self.subTest(dropped=prefix):
                holed = self.tracker.without(*prefix)
                errors = holed.validate()
                self.assertTrue(errors)
                missing = holed.missing_cells()
                self.assertTrue(missing)
                self.assertTrue(all(cell[: len(prefix)] == prefix for cell in missing))
        partial = im.CoverageTracker()
        for key, count in self.tracker.hits.items():
            if key[4] != "sglang_megamoe":
                partial.hits[key] = count
        self.assertEqual(partial.missing_cells(), [])  # every cell still hit ...
        self.assertTrue(partial.validate())  # ... but the preset hole is still reported

    def test_matrix_runtime_budget(self) -> None:
        self.assertLess(self.elapsed_s, RUNTIME_BUDGET_S)

    # -- lowering / simulation --------------------------------------------
    def test_every_point_lowers_to_a_valid_graph(self) -> None:
        self.assertEqual(self.lower_errors, {})

    def test_every_point_simulates(self) -> None:
        self.assertEqual(self.errors, {})

    def test_times_finite_non_negative_and_step_positive(self) -> None:
        """Physical durations: finite, never negative; a step always takes time."""
        for key, r in self.results.items():
            with self.subTest(point=key):
                self.assertGreater(r.total_step_ms, 0.0)
                scalars = [r.total_step_ms, r.compute_bound_ms, r.hbm_bound_ms, r.comm_bound_ms,
                           r.launch_bound_ms, r.hbm_peak_gb]
                for op in im.iter_ops(r.op_results):
                    scalars += [op.t_compute_ms, op.t_hbm_ms, op.t_comm_ms, op.t_launch_ms,
                                op.t_layer_ms, op.t_total_ms, op.flops, op.hbm_weight_bytes,
                                op.hbm_act_kv_bytes, op.comm_bytes]
                bad = [v for v in scalars if not (math.isfinite(v) and v >= 0.0)]
                self.assertEqual(bad, [])

    def test_bound_types_are_canonical(self) -> None:
        for key, r in self.results.items():
            with self.subTest(point=key):
                self.assertIn(r.dominant_bottleneck, BOUND_TYPES)
                self.assertEqual({op.bound_type for op in im.iter_ops(r.op_results)} - set(BOUND_TYPES), set())

    def test_bound_totals_consistent_with_op_results(self) -> None:
        """Per-bound totals are the Σ of op totals by bound; each op is its max bound.

        The makespan lies between the longest single op and the fully serial Σ.
        """
        for key, r in self.results.items():
            with self.subTest(point=key):
                sums = dict.fromkeys(BOUND_TYPES, 0.0)
                for op in r.op_results:
                    bounds = op.bound_breakdown()
                    self.assertTrue(_close(op.t_layer_ms, max(bounds.values())))
                    self.assertEqual(op.bound_type, max(BOUND_TYPES, key=lambda b: (bounds[b], -BOUND_TYPES.index(b))))
                    self.assertTrue(_close(op.t_total_ms, op.t_layer_ms * op.repeat))
                    sums[op.bound_type] += op.t_total_ms
                got = {"compute": r.compute_bound_ms, "hbm": r.hbm_bound_ms,
                       "comm": r.comm_bound_ms, "launch": r.launch_bound_ms}
                for bound in BOUND_TYPES:
                    self.assertTrue(_close(got[bound], sums[bound]), (bound, got[bound], sums[bound]))
                self.assertEqual(r.dominant_bottleneck, max(BOUND_TYPES, key=lambda b: (got[b], -BOUND_TYPES.index(b))))
                serial = sum(sums.values())
                longest = max(op.t_layer_ms for op in r.op_results)
                self.assertLessEqual(longest, r.total_step_ms * (1 + REL))
                self.assertLessEqual(r.total_step_ms, serial * (1 + REL))

    def test_hbm_footprint_consistent(self) -> None:
        for key, r in self.results.items():
            with self.subTest(point=key):
                parts = r.hbm_breakdown_gb
                self.assertTrue(_close(parts["peak"], parts["weights"] + parts["kv_cache"] + parts["activations"]))
                self.assertTrue(_close(r.hbm_peak_gb, parts["peak"]))
                self.assertEqual(r.oom, r.hbm_peak_gb > r.hbm_capacity_gb)

    def test_folded_equals_expanded_evaluation(self) -> None:
        """Layer-template folding is exact: same makespan as the expanded reference."""
        for key, r in self.results.items():
            with self.subTest(point=key, evaluation=r.evaluation):
                e = self.expanded[key]
                self.assertEqual(e.evaluation, "expanded")
                self.assertTrue(_close(r.total_step_ms, e.total_step_ms), (r.total_step_ms, e.total_step_ms))
                self.assertEqual(
                    [o.t_layer_ms for o in r.op_results], [o.t_layer_ms for o in e.op_results]
                )

    def test_result_json_round_trip(self) -> None:
        """``StepSimulationResult`` survives the JSON exporter document losslessly."""
        for key, r in self.results.items():
            with self.subTest(point=key):
                doc = json.loads(json.dumps(to_document([r]), allow_nan=True))
                (record,) = from_document(doc)
                self.assertEqual(dataclasses.asdict(record.result), dataclasses.asdict(r))

    def test_calibrated_mode_never_faster_and_is_live(self) -> None:
        """eta <= 1 can only slow a step down; with eta < 1 it must actually do so."""
        slower = 0
        for (model, chip, strategy, phase, preset, mode), r in self.results.items():
            if mode != im.MODES[1]:
                continue
            ideal = self.results[(model, chip, strategy, phase, preset, im.MODES[0])]
            with self.subTest(point=(model, chip, strategy, phase, preset)):
                self.assertGreaterEqual(r.total_step_ms, ideal.total_step_ms * (1 - REL))
                slower += r.total_step_ms > ideal.total_step_ms * (1 + 1e-6)
        self.assertGreater(slower, 0)

    def test_step_cost_oracle_matches_simulate_step(self) -> None:
        """``L1StepCostOracle.estimate_step`` is ``simulate_step`` on the same bindings."""
        for model, chip, strategy, phase in im.cells():
            dep = im.strategy_deployment(strategy, "none")
            topo = im.chip_topology(chip)
            p = im.WORKLOAD_POINTS[phase]
            with self.subTest(cell=(model, chip, strategy, phase)):
                o = im.oracle(model, topo, dep)
                got = o.estimate_step(im.role_for(strategy, phase), im.batch_state(phase, p["B"], p["S_new"], p["S_ctx"]))
                ref = self.results[(model, chip, strategy, phase, "none", im.MODES[0])]
                self.assertEqual(got.total_step_ms, ref.total_step_ms)
                self.assertEqual(got.bindings, ref.bindings)
                self.assertEqual(
                    [dataclasses.asdict(x) for x in got.op_results],
                    [dataclasses.asdict(x) for x in ref.op_results],
                )


# --------------------------------------------------------------------------- #
# Invariant 10: CLI parity                                                    #
# --------------------------------------------------------------------------- #
def _cli_sample() -> list[tuple[str, str, str, str, str, str]]:
    """Deterministic subset: every model, chip, strategy, phase, preset and mode appears."""
    out = []
    for i, model in enumerate(im.MODELS):
        for j, phase in enumerate(im.PHASES):
            k = 2 * i + j
            out.append((
                model,
                im.CHIPS[k % len(im.CHIPS)],
                im.STRATEGIES[(i + j) % len(im.STRATEGIES)],
                phase,
                im.PRESETS[(k // 2 + j) % len(im.PRESETS)],
                im.MODES[k % len(im.MODES)],
            ))
    return out


class TestCliParity(unittest.TestCase):
    """Invariant 10: ``roofsim simulate --format json`` equals the direct call exactly."""

    def _write_inputs(self, tmp: Path, model: str, chip: str, strategy: str, phase: str, preset: str) -> list[str]:
        p = im.WORKLOAD_POINTS[phase]
        workload = {
            "schema_version": "0.1",
            "workload_id": "invariant-matrix-cli-parity",
            "mode": "single",
            "scenarios": [{
                "name": f"{phase}_point",
                "phase": phase,
                "context_len": p["S_ctx"],
                "new_input_len": p["S_new"],
                "batch_size_per_gpu": p["B"],
            }],
        }
        docs = {
            "graph.simgraph.json": im.graph(model).to_dict(),
            "hardware.json": im.chip_topology_dict(chip, efficiency=im.CALIBRATED_EFFICIENCY),
            "deployment.json": im.strategy_deployment(strategy, preset),
            "workload.json": workload,
        }
        for name, doc in docs.items():
            (tmp / name).write_text(json.dumps(doc), encoding="utf-8")
        argv = [
            "simulate",
            "--graph", str(tmp / "graph.simgraph.json"),
            "--hardware", str(tmp / "hardware.json"),
            "--deployment", str(tmp / "deployment.json"),
            "--workload", str(tmp / "workload.json"),
            "--scenario", f"{phase}_point",
            "--role", im.role_for(strategy, phase),
            "--format", "json",
        ]
        for sym, value in im.EXTRA_BINDINGS.get(model, {}).items():
            argv += ["--bind", f"{sym}={value}"]
        return argv

    def _direct(self, model, chip, strategy, phase, preset, mode) -> StepSimulationResult:
        dep = im.strategy_deployment(strategy, preset)
        return simulate_step(
            im.graph(model), im.chip_topology(chip), dep, im.role_for(strategy, phase), phase,
            im.bindings_for(model, phase), CostModelConfig.from_deployment(dep, mode=mode),
            scenario_name=f"{phase}_point",
        )

    def test_sample_covers_every_axis_value(self) -> None:
        sample = _cli_sample()
        for axis, values in enumerate((im.MODELS, im.CHIPS, im.STRATEGIES, im.PHASES, im.PRESETS, im.MODES)):
            self.assertEqual({point[axis] for point in sample}, set(values), axis)

    def test_cli_json_equals_direct_simulate_step(self) -> None:
        for point in _cli_sample():
            model, chip, strategy, phase, preset, mode = point
            with self.subTest(point=point), tempfile.TemporaryDirectory() as raw:
                tmp = Path(raw)
                argv = self._write_inputs(tmp, model, chip, strategy, phase, preset)
                code, out, err = run_cli(argv + ["--mode", mode, "--out", str(tmp / "out")])
                self.assertEqual(code, 0, err)
                doc = json.loads((tmp / "out" / "results.json").read_text(encoding="utf-8"))
                (record,) = doc["records"]
                self.assertEqual((record["role"], record["phase"], record["mode"]),
                                 (im.role_for(strategy, phase), phase, mode))
                self.assertEqual(record["result"], _result_dict(self._direct(*point)))

    def test_console_entry_point_matches_direct_call(self) -> None:
        """One sampled point through a real ``python -m roofsim.cli`` process."""
        point = _cli_sample()[-1]
        model, chip, strategy, phase, preset, mode = point
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            argv = self._write_inputs(tmp, model, chip, strategy, phase, preset)
            env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
            proc = subprocess.run(
                [sys.executable, "-m", "roofsim.cli", *argv, "--mode", mode, "--out", str(tmp / "out")],
                capture_output=True, text=True, env=env, cwd=str(ROOT), timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            (record,) = json.loads((tmp / "out" / "results.json").read_text(encoding="utf-8"))["records"]
            self.assertEqual(record["result"], _result_dict(self._direct(*point)))


if __name__ == "__main__":
    unittest.main()
