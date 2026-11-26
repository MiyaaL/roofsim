"""DES exporters: table, JSON, CSV and Perfetto, following the conventions of
:mod:`roofsim.exporters` (pure stdlib, ``export_<fmt>(doc, path) -> Path``).

* ``json``     — the full sweep document (``format = roofsim.des.v0.1``).
* ``csv``      — ``des_sweep.csv`` (one row per sweep point, flattened metrics)
  plus ``des_requests.csv`` next to it (one row per request per point).
* ``perfetto`` — Chrome trace-event JSON: one process per sweep point, one
  thread per worker / stage track (``gateway``, ``tokenizer[k]``,
  ``prefill[i]``, ``kv[i]``, ``decode[i]`` / ``pool[i]``), ``ts`` / ``dur`` in
  µs, ``ph: "M"`` name / sort-index metadata as in
  :mod:`roofsim.exporters.perfetto`.
* ``table``    — human-readable summary.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from roofsim.des.metrics import REQUEST_FIELDS
from roofsim.des.runner import DESRun
from roofsim.exporters.csv_export import write_csv

REQUESTS_CSV = "des_requests.csv"

SWEEP_COLUMNS = (
    "label", "driver", "concurrency", "rate", "arrived", "completed", "in_flight",
    "ttft_avg_s", "ttft_p50_s", "ttft_p90_s", "ttft_p99_s",
    "tpot_avg_s", "tpot_p50_s", "tpot_p90_s", "tpot_p99_s",
    "e2e_avg_s", "e2e_p50_s", "e2e_p90_s", "e2e_p99_s",
    "req_per_s", "input_tokens_per_s", "output_tokens_per_s",
    "prefill_util", "decode_util", "slo_met",
)


def sweep_rows(doc: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for run in doc["runs"]:
        m = run["metrics"]
        row: dict[str, Any] = {
            "label": run["label"], "driver": run["driver"],
            "concurrency": run["concurrency"], "rate": run["rate"],
            **{k: m["requests"][k] for k in ("arrived", "completed", "in_flight")},
            **{k: m["throughput"][k] for k in ("req_per_s", "input_tokens_per_s", "output_tokens_per_s")},
        }
        for metric in ("ttft", "tpot", "e2e"):
            for stat in ("avg", "p50", "p90", "p99"):
                row[f"{metric}_{stat}_s"] = m[f"{metric}_s"][stat]
        st = m["stages"]
        row["prefill_util"] = (st.get("prefill") or st.get("pool") or {}).get("utilization")
        row["decode_util"] = (st.get("decode") or st.get("pool") or {}).get("utilization")
        row["slo_met"] = None if run["slo"] is None else run["slo"]["met"]
        rows.append(row)
    return rows


def export_json(doc: dict[str, Any], path: str | Path, runs: Sequence[DESRun] = ()) -> Path:
    p = Path(path)
    p.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return p


def export_csv(doc: dict[str, Any], path: str | Path, runs: Sequence[DESRun] = ()) -> Path:
    p = Path(path)
    write_csv(sweep_rows(doc), SWEEP_COLUMNS, p)
    req_rows = []
    for run in doc["runs"]:
        for r in run.get("requests") or []:
            req_rows.append({"point": run["label"], **r})
    cols = ("point", *REQUEST_FIELDS, "prefill_tokens", "warmup", "ttft", "tpot", "e2e")
    write_csv(req_rows, cols, p.with_name(REQUESTS_CSV))
    return p


def _meta(name: str, pid: int, tid: int, args: dict[str, Any]) -> dict[str, Any]:
    return {"name": name, "ph": "M", "pid": pid, "tid": tid, "args": args}


def build_trace(doc: dict[str, Any], runs: Sequence[DESRun]) -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    for index, (point, run) in enumerate(zip(doc["runs"], runs, strict=True)):
        if run.trace is None:
            continue
        pid = index + 1
        events.append(_meta("process_name", pid, 0, {"name": f"DES {doc.get('scenario', '')} {point['label']}"}))
        events.append(_meta("process_sort_index", pid, 0, {"sort_index": pid}))
        tids = {name: i + 1 for i, name in enumerate(run.trace.tracks)}
        for name, tid in tids.items():
            events.append(_meta("thread_name", pid, tid, {"name": name}))
            events.append(_meta("thread_sort_index", pid, tid, {"sort_index": tid}))
        lanes: dict[int, list[dict[str, Any]]] = {}
        for track, name, start, dur, args in run.trace.spans:
            lanes.setdefault(tids[track], []).append({
                "name": name, "cat": track.split("[")[0], "ph": "X",
                "ts": start * 1e6, "dur": dur * 1e6, "pid": pid, "tid": tids[track],
                "args": {**args, "track": track},
            })
        for tid in sorted(lanes):
            end = 0.0
            for ev in sorted(lanes[tid], key=lambda e: e["ts"]):
                ev["ts"] = max(ev["ts"], end)  # clamp float overlaps, never change dur
                end = ev["ts"] + ev["dur"]
                events.append(ev)
    return {"traceEvents": events, "displayTimeUnit": "ms"}


def export_perfetto(doc: dict[str, Any], path: str | Path, runs: Sequence[DESRun] = ()) -> Path:
    p = Path(path)
    p.write_text(json.dumps(build_trace(doc, runs), allow_nan=False) + "\n", encoding="utf-8")
    return p


def _fmt(v: Any, scale: float = 1.0, digits: int = 3) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "NO"
    if isinstance(v, float):
        return f"{v * scale:.{digits}f}"
    return str(v)


def render(doc: dict[str, Any]) -> str:
    header = ("point", "done", "TTFT avg/p50/p90/p99 (ms)", "TPOT p50/p90 (ms)",
              "req/s", "out tok/s", "P util", "D util", "SLO")
    rows = []
    for row in sweep_rows(doc):
        ttft_s = "/".join(_fmt(row[f"ttft_{s}_s"], 1e3, 2) for s in ("avg", "p50", "p90", "p99"))
        tpot_s = "/".join(_fmt(row[f"tpot_{s}_s"], 1e3, 3) for s in ("p50", "p90"))
        rows.append((row["label"], f"{row['completed']}/{row['arrived']}", ttft_s, tpot_s,
                     _fmt(row["req_per_s"], 1, 2), _fmt(row["output_tokens_per_s"], 1, 1),
                     _fmt(row["prefill_util"], 1, 3), _fmt(row["decode_util"], 1, 3), _fmt(row["slo_met"])))
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
    lines = [f"DES scenario {doc.get('scenario')!r} ({doc['config']['mode']}), sweep over {doc['sweep']['axis']}"]
    lines.append("  ".join(str(h).ljust(w) for h, w in zip(header, widths, strict=True)))
    lines.append("  ".join("-" * w for w in widths))
    for r in rows:
        lines.append("  ".join(str(c).ljust(w) for c, w in zip(r, widths, strict=True)))
    sw = doc["sweep"]
    if sw["slo"]:
        inf = sw["inflection"]
        lines.append(f"SLO {json.dumps(sw['slo'])}: inflection {sw['axis']} = {_fmt(inf) if inf is not None else 'none (no point meets every SLO)'}")
    else:
        lines.append("SLO: none defined in the scenario")
    o = doc["oracle"]
    lines.append(f"oracle: {o['unique_states']} distinct states, {o['hits']}/{o['calls']} memo hits (bucket_bits={o['bucket_bits']})")
    return "\n".join(lines) + "\n"


def export_table(doc: dict[str, Any], path: str | Path, runs: Sequence[DESRun] = ()) -> Path:
    p = Path(path)
    p.write_text(render(doc), encoding="utf-8")
    return p


#: ``format -> (exporter, default file name)``
DES_EXPORTERS: dict[str, tuple[Callable[..., Path], str]] = {
    "table": (export_table, "des_summary.txt"),
    "json": (export_json, "des_results.json"),
    "csv": (export_csv, "des_sweep.csv"),
    "perfetto": (export_perfetto, "des_trace.perfetto.json"),
}

__all__ = [
    "DES_EXPORTERS",
    "REQUESTS_CSV",
    "build_trace",
    "export_csv",
    "export_json",
    "export_perfetto",
    "export_table",
    "render",
    "sweep_rows",
]
