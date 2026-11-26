"""CSV exporter: ``ops.csv`` (one row per op per result) + ``summary.csv`` (one row per result)."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from roofsim.engine.dag_scheduler import StepSimulationResult
from roofsim.engine.sweep import SimulationRecord
from roofsim.exporters._rows import OP_COLUMNS, as_records, op_rows, result_to_rows, summary_columns

SUMMARY_FILENAME = "summary.csv"


def _cell(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, float):
        return repr(v)  # shortest round-trippable form
    return v


def write_csv(rows: Sequence[dict[str, Any]], columns: Sequence[str], path: str | Path) -> Path:
    p = Path(path)
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(columns)
        for row in rows:
            w.writerow([_cell(row.get(c)) for c in columns])
    return p


def export_summary_csv(results: Iterable[SimulationRecord | StepSimulationResult], path: str | Path) -> Path:
    records = as_records(results)
    return write_csv(result_to_rows(records), summary_columns(records), path)


def export_ops_csv(results: Iterable[SimulationRecord | StepSimulationResult], path: str | Path) -> Path:
    return write_csv(op_rows(results), OP_COLUMNS, path)


def export_csv(results: Iterable[SimulationRecord | StepSimulationResult], path: str | Path) -> Path:
    """Write the per-op CSV to ``path`` and ``summary.csv`` next to it; returns ``path``."""
    records = as_records(results)
    p = Path(path)
    export_ops_csv(records, p)
    export_summary_csv(records, p.with_name(SUMMARY_FILENAME))
    return p


__all__ = ["SUMMARY_FILENAME", "export_csv", "export_ops_csv", "export_summary_csv", "write_csv"]
