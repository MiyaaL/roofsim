"""Lossless JSON dump of simulation records (``dataclasses.asdict``), round-trippable."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from roofsim.cost.roofline import OpCostResult
from roofsim.engine.dag_scheduler import StepSimulationResult
from roofsim.engine.sweep import SimulationRecord
from roofsim.exporters._rows import as_records

FORMAT_ID = "roofsim.results.v0.1"


def to_document(results: Iterable[SimulationRecord | StepSimulationResult]) -> dict[str, Any]:
    return {
        "format": FORMAT_ID,
        "records": [dataclasses.asdict(r) for r in as_records(results)],
    }


def export_json(results: Iterable[SimulationRecord | StepSimulationResult], path: str | Path) -> Path:
    p = Path(path)
    p.write_text(json.dumps(to_document(results), indent=2, allow_nan=True) + "\n", encoding="utf-8")
    return p


def _op_from_dict(d: dict[str, Any]) -> OpCostResult:
    d = dict(d)
    d["members"] = [_op_from_dict(m) for m in d.get("members") or []]
    return OpCostResult(**d)


def _result_from_dict(d: dict[str, Any]) -> StepSimulationResult:
    d = dict(d)
    d["op_results"] = [_op_from_dict(o) for o in d.get("op_results") or []]
    return StepSimulationResult(**d)


def record_from_dict(d: dict[str, Any]) -> SimulationRecord:
    d = dict(d)
    if d.get("result") is not None:
        d["result"] = _result_from_dict(d["result"])
    return SimulationRecord(**d)


def from_document(doc: dict[str, Any]) -> list[SimulationRecord]:
    if doc.get("format") != FORMAT_ID:
        raise ValueError(f"Unsupported results format {doc.get('format')!r}")
    return [record_from_dict(r) for r in doc.get("records") or []]


def load_json(path: str | Path) -> list[SimulationRecord]:
    return from_document(json.loads(Path(path).read_text(encoding="utf-8")))


__all__ = ["FORMAT_ID", "export_json", "from_document", "load_json", "record_from_dict", "to_document"]
