"""Unit tests for η(M, N, K) resolution in the calibrated cost mode (M1-04)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import conftest  # noqa: F401  (src path bootstrap)
from roofsim.cost.calibration import nearest_entry, resolve_efficiency

CHIP = {"efficiency_model": {"default_compute_eff": 0.9, "default_hbm_eff": 0.8}}
ENTRIES = [
    {"m": 1, "n": 4096, "k": 4096, "compute_eff": 0.2},
    {"m": 4096, "n": 4096, "k": 4096, "compute_eff": 0.85, "hbm_eff": 0.95},
]


class TestResolveEfficiency(unittest.TestCase):
    def test_ideal_forces_one(self):
        self.assertEqual(resolve_efficiency(CHIP, "roofline_ideal", (1, 1, 1)), (1.0, 1.0))

    def test_defaults(self):
        self.assertEqual(resolve_efficiency(CHIP, "calibrated"), (0.9, 0.8))
        self.assertEqual(resolve_efficiency({}, "calibrated"), (1.0, 1.0))

    def test_nearest_bucket_log_space(self):
        self.assertIs(nearest_entry(ENTRIES, (2, 4096, 4096)), ENTRIES[0])
        self.assertIs(nearest_entry(ENTRIES, (1000, 4096, 4096)), ENTRIES[1])
        # Ties resolve to the first entry.
        self.assertIs(nearest_entry(ENTRIES, (64, 4096, 4096)), ENTRIES[0])

    def test_named_inline_and_file_profiles(self):
        chip = {"efficiency_model": {**CHIP["efficiency_model"], "calibration_profile": "t"}}
        named = {"t": {"entries": ENTRIES}}
        self.assertEqual(resolve_efficiency(chip, "calibrated", (1, 4096, 4096), named), (0.2, 0.8))
        self.assertEqual(resolve_efficiency(chip, "calibrated", (8192, 4096, 4096), named), (0.85, 0.95))
        # No GEMM shape -> defaults.
        self.assertEqual(resolve_efficiency(chip, "calibrated", None, named), (0.9, 0.8))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "table.json"
            path.write_text(json.dumps(ENTRIES), encoding="utf-8")
            chip["efficiency_model"]["calibration_profile"] = str(path)
            self.assertEqual(resolve_efficiency(chip, "calibrated", (1, 4096, 4096)), (0.2, 0.8))
        chip["efficiency_model"]["calibration_profile"] = ENTRIES
        self.assertEqual(resolve_efficiency(chip, "calibrated", (1, 4096, 4096)), (0.2, 0.8))

    def test_validation(self):
        for bad in (0.0, 1.5, "x", True):
            with self.assertRaises(ValueError):
                resolve_efficiency({"efficiency_model": {"default_compute_eff": bad}}, "calibrated")
        with self.assertRaises(ValueError):
            resolve_efficiency(CHIP, "parametric")
        with self.assertRaises(ValueError):
            resolve_efficiency(
                {"efficiency_model": {"calibration_profile": [{"m": 1}]}}, "calibrated", (1, 1, 1)
            )
        with self.assertRaises(ValueError):
            resolve_efficiency(
                {"efficiency_model": {"calibration_profile": "missing"}}, "calibrated", (1, 1, 1)
            )


if __name__ == "__main__":
    unittest.main()
