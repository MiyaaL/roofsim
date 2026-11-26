"""Perfetto / Chrome trace-event JSON exporter.

Output: ``{"traceEvents": [...], "displayTimeUnit": "ms"}``.

* Every OK result becomes one *process* (integer ``pid = index + 1``) named
  ``"<scenario> / <role> (<phase>)"``; every stream (the scheduler's string
  ``tid``) becomes an integer thread in first-appearance order, named after the
  stream.  ``ph: "M"`` ``process_name`` / ``thread_name`` / ``*_sort_index``
  metadata events carry the names.  The scheduler's original ``pid`` / ``tid``
  strings are preserved in ``args.role`` / ``args.stream``.
* ``X`` events are otherwise copied verbatim from
  :attr:`StepSimulationResult.trace_events` (``ts`` / ``dur`` in µs).  On each
  thread, events are sorted by ``ts`` and ``ts`` is clamped to the previous
  event's end, removing the sub-femtosecond float overlaps that summing
  durations produces (``dur`` is never changed, so ``Σ dur`` is exact).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from roofsim.engine.dag_scheduler import StepSimulationResult
from roofsim.engine.sweep import SimulationRecord
from roofsim.exporters._rows import as_records, ok_records


def _meta(name: str, pid: int, tid: int, args: dict[str, Any]) -> dict[str, Any]:
    return {"name": name, "ph": "M", "pid": pid, "tid": tid, "args": args}


def build_trace(results: Iterable[SimulationRecord | StepSimulationResult]) -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    for index, rec in enumerate(ok_records(as_records(results))):
        res = rec.result
        assert res is not None
        pid = index + 1
        label = f"{rec.scenario} / {rec.role} ({rec.phase})"
        if rec.point_index is not None:
            label = f"#{rec.point_index} {label}"
        events.append(_meta("process_name", pid, 0, {"name": label}))
        events.append(_meta("process_sort_index", pid, 0, {"sort_index": pid}))
        tids: dict[str, int] = {}
        per_tid: dict[int, list[dict[str, Any]]] = {}
        for ev in res.trace_events:
            stream = str(ev.get("tid", "main"))
            if stream not in tids:
                tids[stream] = len(tids) + 1
                events.append(_meta("thread_name", pid, tids[stream], {"name": stream}))
                events.append(_meta("thread_sort_index", pid, tids[stream], {"sort_index": tids[stream]}))
            out = dict(ev)
            out["args"] = {**dict(ev.get("args") or {}), "role": ev.get("pid"), "stream": stream}
            out["pid"] = pid
            out["tid"] = tids[stream]
            per_tid.setdefault(out["tid"], []).append(out)
        for tid in sorted(per_tid):
            lane = sorted(per_tid[tid], key=lambda e: float(e["ts"]))
            end = 0.0
            for ev in lane:
                ts = max(float(ev["ts"]), end)
                ev["ts"] = ts
                ev["dur"] = float(ev["dur"])
                end = ts + ev["dur"]
            events.extend(lane)
    return {"traceEvents": events, "displayTimeUnit": "ms"}


def export_perfetto(results: Iterable[SimulationRecord | StepSimulationResult], path: str | Path) -> Path:
    p = Path(path)
    p.write_text(json.dumps(build_trace(results), allow_nan=False) + "\n", encoding="utf-8")
    return p


__all__ = ["build_trace", "export_perfetto"]
