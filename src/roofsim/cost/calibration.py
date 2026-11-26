"""Efficiency (η) resolution for the dual-mode cost model (Milestone M1-04).

Mode 1 (``roofline_ideal``) always uses η = 1.0.  Mode 2 (``calibrated``) reads
``chip_profile["efficiency_model"]``:

* ``default_compute_eff`` / ``default_hbm_eff`` (default 1.0) apply to every op.
* ``calibration_profile`` optionally names a measured η(M, N, K) table.  The
  schema types it as ``string | null``; the string is resolved, in order, as a
  key of ``CostModelConfig.calibration_profiles`` or as a path to a JSON file.
  An inline list/mapping is accepted as well for programmatic use.

Table format (JSON)::

    {"entries": [{"m": 1024, "n": 4096, "k": 4096,
                  "compute_eff": 0.82, "hbm_eff": 0.91}, ...]}

(a bare list of entries is equivalent).  Lookup is nearest-bucket in log-space:
the entry minimising ``Σ |ln m − ln m_b|`` over (M, N, K) wins, ties going to
the first entry.  Missing ``compute_eff`` / ``hbm_eff`` keys in an entry fall
back to the chip defaults.  Ops without a GEMM shape (no M/N/K) use the
defaults.  Pure standard library.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

MODE_IDEAL = "roofline_ideal"
MODE_CALIBRATED = "calibrated"
COST_MODES = (MODE_IDEAL, MODE_CALIBRATED)


def _check_eta(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} must be a number in (0, 1], got {value!r}")
    eta = float(value)
    if not 0.0 < eta <= 1.0:
        raise ValueError(f"{where} must be in (0, 1], got {eta}")
    return eta


def _load_table(
    profile: Any, named: Mapping[str, Any] | None
) -> list[Mapping[str, Any]] | None:
    if profile is None:
        return None
    data: Any = profile
    if isinstance(profile, str):
        if named and profile in named:
            data = named[profile]
        else:
            path = Path(profile)
            if not path.is_file():
                raise ValueError(
                    f"calibration_profile {profile!r} is neither a registered profile "
                    "nor a readable JSON file"
                )
            data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, Mapping):
        data = data.get("entries", [])
    if not isinstance(data, Sequence) or isinstance(data, (str, bytes)):
        raise ValueError("calibration table must be a list of entries or {'entries': [...]}")
    entries = []
    for i, entry in enumerate(data):
        if not isinstance(entry, Mapping) or not all(k in entry for k in ("m", "n", "k")):
            raise ValueError(f"calibration entry #{i} must declare 'm', 'n' and 'k'")
        entries.append(entry)
    return entries or None


def _log(x: float) -> float:
    return math.log(max(float(x), 1.0))


def nearest_entry(
    entries: Sequence[Mapping[str, Any]], mnk: tuple[float, float, float]
) -> Mapping[str, Any]:
    """Nearest calibration bucket for ``mnk`` (log-space L1 distance, first wins ties)."""
    target = tuple(_log(v) for v in mnk)
    best, best_d = entries[0], math.inf
    for entry in entries:
        d = sum(
            abs(t - _log(entry[key]))
            for t, key in zip(target, ("m", "n", "k"), strict=True)
        )
        if d < best_d:
            best, best_d = entry, d
    return best


def resolve_efficiency(
    chip_profile: Mapping[str, Any],
    mode: str,
    mnk: tuple[float, float, float] | None = None,
    named_profiles: Mapping[str, Any] | None = None,
) -> tuple[float, float]:
    """Return ``(η_compute, η_hbm)`` for one op under ``mode``."""
    if mode not in COST_MODES:
        raise ValueError(f"Unknown cost mode {mode!r}; expected one of {COST_MODES}")
    if mode == MODE_IDEAL:
        return 1.0, 1.0
    em = chip_profile.get("efficiency_model") or {}
    eta_c = _check_eta(em.get("default_compute_eff", 1.0), "default_compute_eff")
    eta_h = _check_eta(em.get("default_hbm_eff", 1.0), "default_hbm_eff")
    entries = _load_table(em.get("calibration_profile"), named_profiles)
    if entries and mnk is not None:
        entry = nearest_entry(entries, mnk)
        if "compute_eff" in entry:
            eta_c = _check_eta(entry["compute_eff"], "calibration compute_eff")
        if "hbm_eff" in entry:
            eta_h = _check_eta(entry["hbm_eff"], "calibration hbm_eff")
    return eta_c, eta_h


__all__ = [
    "COST_MODES",
    "MODE_CALIBRATED",
    "MODE_IDEAL",
    "nearest_entry",
    "resolve_efficiency",
]
