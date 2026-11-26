"""Aligned plain-text terminal tables (summary + top-N ops per result)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from roofsim.engine.dag_scheduler import StepSimulationResult
from roofsim.engine.sweep import SimulationRecord
from roofsim.exporters._rows import as_records, is_sweep, ok_records, param_keys, top_ops


def fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if value == 0.0:
            return "0"
        if abs(value) >= 1e6 or abs(value) < 10 ** -digits:
            return f"{value:.{digits - 1}e}"
        return f"{value:.{digits}f}"
    return str(value)


def render_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    cells = [[fmt(c) for c in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in cells:
        for i, c in enumerate(row):
            widths[i] = max(widths[i], len(c))

    def line(values: Sequence[str]) -> str:
        return "  ".join(v.ljust(w) for v, w in zip(values, widths, strict=True)).rstrip()

    out = [line(headers), line(["-" * w for w in widths])]
    out.extend(line(r) for r in cells)
    return "\n".join(out)


def _summary(records: Sequence[SimulationRecord]) -> str:
    keys = param_keys(records)
    headers = ["#"] * is_sweep(records) + ["scenario", "role"] + keys + [
        "status",
        "step_ms",
        "bottleneck",
        "hbm_peak_gb",
        "hbm_cap_gb",
        "oom",
        "tok/s/gpu",
        "slo",
        "error",
    ]
    rows = []
    for r in records:
        m = r.metrics
        row: list[Any] = [r.point_index] if is_sweep(records) else []
        row += [r.scenario, r.role] + [r.params.get(k) for k in keys]
        if r.ok:
            row += [
                "ok",
                m.get("step_ms"),
                m.get("dominant_bottleneck"),
                m.get("hbm_peak_gb"),
                m.get("hbm_capacity_gb"),
                "OOM" if m.get("oom") else "no",
                m.get("tokens_per_s_per_gpu"),
                {True: "pass", False: "FAIL"}.get(m.get("slo_pass"), "-"),
                None,
            ]
        else:
            row += ["error", None, None, None, None, None, None, None, r.error]
        rows.append(row)
    return render_table(headers, rows)


def render(results: Iterable[SimulationRecord | StepSimulationResult], top_n: int = 10) -> str:
    """Summary table, then the top-``top_n`` ops by ``t_total_ms`` for each OK result."""
    records = as_records(results)
    parts = [_summary(records)]
    if top_n > 0 and not is_sweep(records):
        for r in ok_records(records):
            ops = top_ops(r, top_n)
            parts.append(f"\nTop {len(ops)} ops — {r.scenario} / {r.role} ({r.phase})")
            parts.append(
                render_table(
                    ["node_id", "op_type", "bound", "repeat", "t_total_ms", "t_layer_ms"],
                    [[o.node_id, o.op_type, o.bound_type, o.repeat, o.t_total_ms, o.t_layer_ms] for o in ops],
                )
            )
    return "\n".join(parts) + "\n"


def export_table(
    results: Iterable[SimulationRecord | StepSimulationResult], path: str | Path, top_n: int = 10
) -> Path:
    p = Path(path)
    p.write_text(render(results, top_n), encoding="utf-8")
    return p


__all__ = ["export_table", "fmt", "render", "render_table"]
