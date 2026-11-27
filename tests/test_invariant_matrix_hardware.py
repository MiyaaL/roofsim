"""Simulation-level invariant matrix: chips, precision, bound regime, scaling, OOM (#33).

Invariants 2 (cross-chip ordering), 3 (precision / dequant fallback), 4 (bound
regime), 7 (monotonicity & resource scaling) and 9 (OOM) over the matrix of
``tests/fixtures/invariant_matrix.py``.  Every expected direction or ratio is
derived from the chip tables in ``tests/fixtures/hardware_matrix.py``; no step
time is hard-coded.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "src"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fixtures import hardware_matrix as hm  # noqa: E402
from fixtures import invariant_matrix as im  # noqa: E402
from roofsim.cost.calibration import MODE_CALIBRATED, MODE_IDEAL  # noqa: E402

REL = 1e-9
SCALING_PRESETS = ("none", "sglang_megamoe")


def _le(a: float, b: float, rel: float = REL) -> bool:
    """``a <= b`` up to floating-point round-off."""
    return a <= b * (1 + rel) + 1e-15


def _close(a: float, b: float, rel: float = REL) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=1e-15)


def _profile(chip: str) -> dict:
    return hm.CHIP_PROFILES[chip]


def _base_cells():
    """``(model, strategy, phase)`` triples (the chip is the varied axis)."""
    return itertools.product(im.MODELS, im.STRATEGIES, im.PHASES)


# --------------------------------------------------------------------------- #
# Invariant 2: cross-chip ordering                                            #
# --------------------------------------------------------------------------- #
class TestCrossChipInvariants(unittest.TestCase):
    def test_step_ratio_is_sandwiched_by_resource_ratios(self) -> None:
        """For any two chips, step_a / step_b lies within the per-resource capability ratios.

        Each op bound is linear in one resource (compute per dtype, HBM bandwidth,
        fabric bandwidth or fabric alpha), the op time is a max of bounds and the
        makespan is monotone and positively homogeneous in op durations.
        """
        for model, strategy, phase in _base_cells():
            results = {c: im.simulate_cell(model, c, strategy, phase) for c in im.CHIPS}
            dtypes = set().union(*(im.compute_dtypes(r) for r in results.values()))
            for a, b in itertools.permutations(im.CHIPS, 2):
                lo, hi = im.resource_ratio_bounds(a, b, dtypes)
                ratio = results[a].total_step_ms / results[b].total_step_ms
                with self.subTest(model=model, strategy=strategy, phase=phase, pair=(a, b)):
                    self.assertTrue(_le(lo, ratio) and _le(ratio, hi), (lo, ratio, hi))

    def test_b300_h200_h100_ordering_on_compute_bound_prefill(self) -> None:
        """B300 >= H200 >= H100 on every resource in the chip table, so step time is ordered."""
        chain = ("B300", "H200", "H100")
        for model, strategy in itertools.product(im.MODELS, im.STRATEGIES):
            results = {c: im.simulate_cell(model, c, strategy, "prefill") for c in chain}
            dtypes = set().union(*(im.compute_dtypes(r) for r in results.values()))
            for fast, slow in itertools.pairwise(chain):
                with self.subTest(model=model, strategy=strategy, pair=(fast, slow)):
                    self.assertTrue(im.dominates(fast, slow, dtypes), "chip table no longer ordered")
                    self.assertTrue(_le(results[fast].total_step_ms, results[slow].total_step_ms))
            if strategy == "colocated_tp1":  # comm-free baseline: the regime the issue names
                with self.subTest(model=model, regime="compute-bound prefill"):
                    self.assertEqual(results["H100"].dominant_bottleneck, "compute")
                    self.assertLess(results["B300"].total_step_ms, results["H200"].total_step_ms)

    def test_fp4_ops_get_the_full_dequant_fallback_penalty_on_hopper(self) -> None:
        """FP4 ops on Hopper run at the dequantised FP8 rate.

        B300's per-op compute advantage on FP4 ops therefore equals
        ``pflops_B300[fp4] / pflops_hopper[fp8]``, which exceeds its FP8 advantage.
        At step level the FP4 model gains more on B300 than its FP8-cast twin.
        """
        b300 = _profile("B300")
        for model in sorted(hm.FP4_MODELS):
            for strategy, phase in itertools.product(im.STRATEGIES, im.PHASES):
                ref = im.simulate_cell(model, "B300", strategy, phase)
                ref_ops = {op.node_id: op for op in im.iter_ops(ref.op_results)}
                for chip in im.HOPPER_CHIPS:
                    hop = _profile(chip)
                    fp4_ratio = hm.effective_compute_pflops(b300, "fp4") / hm.effective_compute_pflops(hop, "fp4")
                    fp8_ratio = hm.effective_compute_pflops(b300, "fp8") / hm.effective_compute_pflops(hop, "fp8")
                    self.assertGreater(fp4_ratio, fp8_ratio)
                    r = im.simulate_cell(model, chip, strategy, phase)
                    fp4_ops = [op for op in im.iter_ops(r.op_results) if op.compute_dtype == "fp4" and op.flops > 0]
                    with self.subTest(model=model, chip=chip, strategy=strategy, phase=phase):
                        self.assertTrue(fp4_ops)
                        for op in fp4_ops:
                            got = op.t_compute_ms / ref_ops[op.node_id].t_compute_ms
                            self.assertTrue(_close(got, fp4_ratio), (op.node_id, got, fp4_ratio))
                            self.assertGreaterEqual(got, fp8_ratio)
        for model in sorted(hm.FP4_MODELS):
            g8 = im.cast_precision(im.graph(model), "fp4", "fp8")
            for chip in im.HOPPER_CHIPS:
                adv4 = (im.simulate_cell(model, chip, "colocated_tp1", "prefill").total_step_ms
                        / im.simulate_cell(model, "B300", "colocated_tp1", "prefill").total_step_ms)
                adv8 = (im.simulate_cell(model, chip, "colocated_tp1", "prefill", g=g8).total_step_ms
                        / im.simulate_cell(model, "B300", "colocated_tp1", "prefill", g=g8).total_step_ms)
                with self.subTest(model=model, chip=chip, regime="step-level prefill advantage"):
                    self.assertGreater(adv4, adv8)

    def test_h20_slower_on_compute_bound_prefill_but_not_on_hbm_bound_decode(self) -> None:
        """H20 trades FP8 PFLOPS (0.296 vs 1.979) for faster HBM (4.0 vs 3.35 TB/s) than H100.

        Compute-bound prefill must be slower on H20.  HBM-bound decode must not be
        slower, and cannot be faster than the HBM bandwidth ratio allows.
        """
        h20, h100 = _profile("H20"), _profile("H100")
        self.assertLess(h20["compute_pflops"]["fp8"], h100["compute_pflops"]["fp8"])
        self.assertGreater(h20["hbm"]["bandwidth_tbps"], h100["hbm"]["bandwidth_tbps"])
        bw_ratio = h100["hbm"]["bandwidth_tbps"] / h20["hbm"]["bandwidth_tbps"]
        checked = {"prefill": 0, "decode": 0}
        for model, strategy in itertools.product(im.MODELS, im.STRATEGIES):
            p20 = im.simulate_cell(model, "H20", strategy, "prefill")
            p100 = im.simulate_cell(model, "H100", strategy, "prefill")
            if p100.dominant_bottleneck == "compute":
                checked["prefill"] += 1
                with self.subTest(model=model, strategy=strategy, phase="prefill"):
                    self.assertGreater(p20.total_step_ms, p100.total_step_ms)
            d20 = im.simulate_cell(model, "H20", strategy, "decode", B=1)
            d100 = im.simulate_cell(model, "H100", strategy, "decode", B=1)
            if d20.dominant_bottleneck == d100.dominant_bottleneck == "hbm":
                checked["decode"] += 1
                with self.subTest(model=model, strategy=strategy, phase="decode"):
                    ratio = d20.total_step_ms / d100.total_step_ms
                    self.assertTrue(_le(bw_ratio, ratio) and _le(ratio, 1.0), (bw_ratio, ratio))
        self.assertGreaterEqual(checked["prefill"], len(im.MODELS))  # at least the tp=1 baseline
        self.assertGreaterEqual(checked["decode"], len(im.MODELS))


# --------------------------------------------------------------------------- #
# Invariant 3: precision                                                      #
# --------------------------------------------------------------------------- #
class TestPrecisionInvariants(unittest.TestCase):
    def test_requires_dequant_exactly_for_fp4_on_non_native_chips(self) -> None:
        """Dequantisation is flagged iff an op computes in a dtype the chip lacks natively."""
        for model, chip, strategy, phase in im.cells():
            caps = _profile(chip)["precision_capabilities"]
            for preset in im.PRESETS:
                r = im.simulate_cell(model, chip, strategy, phase, preset=preset)
                with self.subTest(model=model, chip=chip, strategy=strategy, phase=phase, preset=preset):
                    for op in im.iter_ops(r.op_results):
                        if op.members:
                            expected = any(m.requires_dequant for m in im.iter_ops(op.members))
                        else:
                            expected = op.flops > 0 and caps[op.compute_dtype] != "native"
                        self.assertEqual(op.requires_dequant, expected, op.node_id)
                        if op.requires_dequant and not op.members:
                            self.assertEqual(op.compute_dtype, "fp4")
                            self.assertEqual(op.effective_compute_dtype, caps["fp4"].removeprefix("dequant_to_"))

    def test_fp4_to_fp8_never_speeds_up_b300_nor_slows_hopper_compute(self) -> None:
        """FP8 weights cost B300 its native FP4 rate (and 2x bytes everywhere).

        On Hopper FP4 was already dequantised to FP8, so compute time is unchanged.
        """
        for model in sorted(hm.FP4_MODELS):
            g8 = im.cast_precision(im.graph(model), "fp4", "fp8")
            self.assertFalse(any(n.compute_dtype == "fp4" for n in g8.nodes))
            for chip, strategy, phase in itertools.product(im.CHIPS, im.STRATEGIES, im.PHASES):
                for preset in ("none", "sglang_megamoe"):
                    r4 = im.simulate_cell(model, chip, strategy, phase, preset=preset)
                    r8 = im.simulate_cell(model, chip, strategy, phase, preset=preset, g=g8)
                    with self.subTest(model=model, chip=chip, strategy=strategy, phase=phase, preset=preset):
                        self.assertFalse(any(op.requires_dequant for op in im.iter_ops(r8.op_results)))
                        if _profile(chip)["precision_capabilities"]["fp4"] == "native":
                            self.assertTrue(_le(r4.total_step_ms, r8.total_step_ms))
                        else:
                            c4 = [op.t_compute_ms for op in im.iter_ops(r4.op_results)]
                            c8 = [op.t_compute_ms for op in im.iter_ops(r8.op_results)]
                            self.assertEqual(len(c4), len(c8))
                            for a, b in zip(c4, c8, strict=True):
                                self.assertTrue(_le(b, a))


# --------------------------------------------------------------------------- #
# Invariant 4: bound regime                                                   #
# --------------------------------------------------------------------------- #
#: Long-prompt prefill and single-sequence decode.  A decode step adds no new
#: image, so the VLM binds ``M_vis = 0`` there (vision prefix gating: #37).
PREFILL_REGIME = {"B": 1, "S_new": 8192, "S_ctx": 8192}
DECODE_REGIME = {"B": 1, "S_new": 1, "S_ctx": 4096}


class TestBoundRegimeInvariants(unittest.TestCase):
    def test_prefill_is_compute_dominated_and_decode_is_hbm_dominated(self) -> None:
        """Large-S_new prefill has GEMM arithmetic intensity well above every ridge point.

        Small-B decode re-reads all weights for one token per sequence, so it
        flips to HBM.  Checked on the comm-free degree-1 baseline on every chip.
        """
        for model, chip in itertools.product(im.MODELS, im.CHIPS):
            extra = {"M_vis": 0} if "M_vis" in im.EXTRA_BINDINGS.get(model, {}) else None
            pre = im.simulate_cell(model, chip, "colocated_tp1", "prefill", **PREFILL_REGIME)
            dec = im.simulate_cell(model, chip, "colocated_tp1", "decode", extra=extra, **DECODE_REGIME)
            with self.subTest(model=model, chip=chip):
                self.assertEqual(pre.dominant_bottleneck, "compute")
                self.assertEqual(dec.dominant_bottleneck, "hbm")

    def test_launch_floor_never_decreases_time_and_only_flips_sub_floor_ops(self) -> None:
        """The launch floor is a ``max`` term: ops already above it keep their bound and time."""
        flipped = 0
        for model, chip, strategy, phase in im.cells():
            for preset in SCALING_PRESETS:
                base = im.simulate_cell(model, chip, strategy, phase, preset=preset)
                dep = im.strategy_deployment(strategy, preset, enable_launch_floor=True)
                floor = im.simulate_cell(model, chip, strategy, phase, preset=preset, deployment=dep)
                launch_ms = _profile(chip)["launch_overhead_us"] * 1e-3
                with self.subTest(model=model, chip=chip, strategy=strategy, phase=phase, preset=preset):
                    self.assertTrue(_le(base.total_step_ms, floor.total_step_ms))
                    for a, b in zip(base.op_results, floor.op_results, strict=True):
                        self.assertEqual(a.node_id, b.node_id)
                        self.assertTrue(_close(b.t_launch_ms, launch_ms))
                        self.assertTrue(_le(a.t_layer_ms, b.t_layer_ms))
                        if a.bound_type != b.bound_type:
                            flipped += 1
                            self.assertEqual(b.bound_type, "launch")
                            self.assertLess(a.t_layer_ms, launch_ms)
                        elif a.t_layer_ms > launch_ms:
                            self.assertEqual(a.t_layer_ms, b.t_layer_ms)
        self.assertGreater(flipped, 0, "launch floor never engaged: invariant is vacuous")


# --------------------------------------------------------------------------- #
# Invariant 7: monotonicity & scaling                                         #
# --------------------------------------------------------------------------- #
FACTORS = (1, 2, 4, 8)


class TestMonotonicityInvariants(unittest.TestCase):
    def test_non_decreasing_in_batch_new_tokens_and_context(self) -> None:
        """More sequences, new tokens or cached context never make a step cheaper."""
        strict = {"B": 0, "S_new": 0, "S_ctx": 0}
        for model, chip, strategy, phase in im.cells():
            base = im.WORKLOAD_POINTS[phase]
            axes = ("B", "S_ctx") if phase == "decode" else ("B", "S_new", "S_ctx")
            for axis in axes:
                steps = []
                for f in FACTORS:
                    point = dict(base)
                    point[axis] = base[axis] * f
                    if point["S_ctx"] < point["S_new"]:
                        point["S_ctx"] = point["S_new"]
                    steps.append(im.simulate_cell(model, chip, strategy, phase, **point).total_step_ms)
                with self.subTest(model=model, chip=chip, strategy=strategy, phase=phase, axis=axis):
                    for lo, hi in itertools.pairwise(steps):
                        self.assertTrue(_le(lo, hi), steps)
                strict[axis] += steps[-1] > steps[0] * (1 + 1e-6)
                if axis == "S_ctx" and phase == "decode":  # every fixture declares a KV cache (#38)
                    with self.subTest(model=model, chip=chip, strategy=strategy, live="S_ctx"):
                        self.assertGreater(steps[-1], steps[0])  # KV reads grow with context
        self.assertEqual([a for a, n in strict.items() if n == 0], [], "an axis never mattered")

    def test_scaling_a_resource_up_never_slows_a_step(self) -> None:
        """Doubling PFLOPS, HBM bandwidth or link bandwidth can only shrink a bound.

        Each also strictly speeds up the regime it dominates.
        """
        edits = {"pflops": {"pflops_scale": 2.0}, "hbm_bw": {"hbm_bw_scale": 2.0},
                 "link_bw": {"link_bw_scale": 2.0}}
        dominant_of = {"pflops": "compute", "hbm_bw": "hbm", "link_bw": "comm"}
        sped_up = dict.fromkeys(edits, 0)
        for model, chip, strategy, phase in im.cells():
            for preset in SCALING_PRESETS:
                base = im.simulate_cell(model, chip, strategy, phase, preset=preset)
                for name, kw in edits.items():
                    topo = im.chip_topology(chip, **kw)
                    r = im.simulate_cell(model, chip, strategy, phase, preset=preset, topology=topo)
                    with self.subTest(model=model, chip=chip, strategy=strategy, phase=phase,
                                      preset=preset, scaled=name):
                        self.assertTrue(_le(r.total_step_ms, base.total_step_ms))
                        for a, b in zip(base.op_results, r.op_results, strict=True):
                            self.assertTrue(_le(b.t_layer_ms, a.t_layer_ms), a.node_id)
                        if base.dominant_bottleneck == dominant_of[name]:
                            self.assertLess(r.total_step_ms, base.total_step_ms)
                            sped_up[name] += 1
        self.assertEqual([k for k, n in sped_up.items() if n == 0], [], "a scaling edit was never live")

    def test_calibrated_ge_ideal_when_eta_le_one_and_equal_at_unit_eta(self) -> None:
        """eta <= 1 divides every throughput bound by eta, so calibration can only add time.

        At eta = 1 calibrated and ideal modes must agree exactly.
        """
        unit = {c: im.chip_topology(c, calibrated=False) for c in im.CHIPS}
        for model, chip, strategy, phase in im.cells():
            for preset in SCALING_PRESETS:
                ideal = im.simulate_cell(model, chip, strategy, phase, preset=preset, mode=MODE_IDEAL)
                cal = im.simulate_cell(model, chip, strategy, phase, preset=preset, mode=MODE_CALIBRATED)
                cal1 = im.simulate_cell(model, chip, strategy, phase, preset=preset, mode=MODE_CALIBRATED,
                                        topology=unit[chip])
                ideal1 = im.simulate_cell(model, chip, strategy, phase, preset=preset, mode=MODE_IDEAL,
                                          topology=unit[chip])
                with self.subTest(model=model, chip=chip, strategy=strategy, phase=phase, preset=preset):
                    self.assertTrue(_le(ideal.total_step_ms, cal.total_step_ms))
                    for a, b in zip(ideal.op_results, cal.op_results, strict=True):
                        self.assertTrue(_le(a.t_layer_ms, b.t_layer_ms), a.node_id)
                    self.assertEqual(ideal.total_step_ms, ideal1.total_step_ms)  # ideal ignores eta
                    self.assertEqual(cal1.total_step_ms, ideal1.total_step_ms)
                    self.assertEqual(
                        [op.t_layer_ms for op in cal1.op_results], [op.t_layer_ms for op in ideal1.op_results]
                    )


# --------------------------------------------------------------------------- #
# Invariant 9: OOM                                                            #
# --------------------------------------------------------------------------- #
_TIME_FIELDS = ("total_step_ms", "compute_bound_ms", "hbm_bound_ms", "comm_bound_ms",
                "launch_bound_ms", "dominant_bottleneck", "hbm_peak_gb", "hbm_breakdown_gb")


class TestOomInvariants(unittest.TestCase):
    def test_capacity_below_peak_flips_oom_without_changing_any_time(self) -> None:
        """Capacity is a pure feasibility check: it never feeds back into the cost model."""
        for model, chip, strategy, phase in im.cells():
            base = im.simulate_cell(model, chip, strategy, phase)
            self.assertFalse(base.oom)
            for factor, expect_oom in ((0.5, True), (0.999, True), (2.0, False)):
                topo = im.chip_topology(chip, capacity_gb=base.hbm_peak_gb * factor)
                r = im.simulate_cell(model, chip, strategy, phase, topology=topo)
                with self.subTest(model=model, chip=chip, strategy=strategy, phase=phase, factor=factor):
                    self.assertEqual(r.oom, expect_oom)
                    self.assertTrue(_close(r.hbm_capacity_gb, base.hbm_peak_gb * factor))
                    for name in _TIME_FIELDS:
                        self.assertEqual(getattr(r, name), getattr(base, name), name)
                    self.assertEqual(
                        [dataclasses.asdict(o) for o in r.op_results],
                        [dataclasses.asdict(o) for o in base.op_results],
                    )


if __name__ == "__main__":
    unittest.main()
