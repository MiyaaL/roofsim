"""Run metrics, SLO evaluation and the sweep inflection point.

Definitions (seconds unless the key says ``_ms``):

* ``ttft = first_token - arrival`` (in P-D the first token is emitted by the
  prefill step and delivered once the KV cache reached the decode side).
* ``tpot = (last_token - first_token) / (output_len - 1)`` for ``output_len >= 2``.
* ``e2e = last_token - arrival``.
* Percentiles use linear interpolation between order statistics (NumPy's
  default ``linear`` method); ``avg`` is the arithmetic mean.
* Latency statistics cover completed requests whose arrival index is
  ``>= warmup``.  Throughput counts every request completing inside the
  window ``[t0, t1]``: ``t0`` = arrival of request ``warmup`` (0 without
  warm-up), ``t1`` = the horizon (``--duration``) or the last completion.
* Utilisation and time-averaged queue lengths are taken over ``[0, horizon]``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from roofsim.des.engine import Request, Simulator

STATS = ("avg", "p50", "p90", "p99")
_SLO_KEY = re.compile(r"^(ttft|tpot|e2e)_(avg|p50|p90|p99)_(s|ms)$")
REQUEST_FIELDS = (
    "rid", "client", "context_len", "cached_tokens", "tokenize_len", "output_len",
    "arrival", "gateway_start", "gateway_done", "tokenize_start", "tokenized",
    "prefill_worker", "prefill_start", "prefill_end", "kv_start", "kv_done",
    "decode_worker", "decode_start", "first_token", "last_token",
)


def percentile(sorted_values: Sequence[float], q: float) -> float | None:
    if not sorted_values:
        return None
    pos = (len(sorted_values) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def summarize(values: Iterable[float]) -> dict[str, Any]:
    v = sorted(values)
    return {
        "count": len(v),
        "avg": sum(v) / len(v) if v else None,
        "p50": percentile(v, 50),
        "p90": percentile(v, 90),
        "p99": percentile(v, 99),
        "max": v[-1] if v else None,
    }


def ttft(r: Request) -> float | None:
    return None if r.first_token is None else r.first_token - r.arrival


def tpot(r: Request) -> float | None:
    if r.output_len < 2 or r.first_token is None or r.last_token is None:
        return None
    return (r.last_token - r.first_token) / (r.output_len - 1)


def request_record(r: Request, warmup: int) -> dict[str, Any]:
    rec = {f: getattr(r, f) for f in REQUEST_FIELDS}
    rec["prefill_tokens"] = r.miss_tokens
    rec["warmup"] = r.rid < warmup
    rec["ttft"] = ttft(r)
    rec["tpot"] = tpot(r)
    rec["e2e"] = None if r.last_token is None else r.last_token - r.arrival
    return rec


def run_metrics(sim: Simulator, warmup: int = 0) -> dict[str, Any]:
    reqs = sim.requests
    done = [r for r in reqs if r.last_token is not None]
    measured = [r for r in done if r.rid >= warmup]
    horizon = sim.horizon
    t0 = reqs[warmup].arrival if warmup and len(reqs) > warmup else 0.0
    t1 = horizon if sim._duration is not None else max((r.last_token for r in done), default=0.0)
    window = [r for r in done if t0 <= r.last_token <= t1]  # type: ignore[operator]
    span = t1 - t0
    out_tok = sum(r.output_len for r in window)
    in_tok = sum(r.context_len for r in window)

    stages: dict[str, Any] = {
        "gateway": sim.gateway.stats(horizon),
        "tokenizer": sim.tokenizer.stats(horizon),
    }

    def _pool(workers: Sequence[Any]) -> dict[str, Any]:
        per = [w.stats(horizon) for w in workers]
        steps = sum(p["steps"] for p in per)
        return {
            "role": workers[0].role,
            "workers": len(workers),
            "utilization": sum(p["utilization"] for p in per) / len(per),
            "steps": steps,
            "mean_batch": sum(w.batch_sum for w in workers) / steps if steps else 0.0,
            "max_batch": max(p["max_batch"] for p in per),
            "prefill_tokens_per_s": sum(p["prefill_tokens"] for p in per) / horizon if horizon > 0 else 0.0,
            "decode_tokens_per_s": sum(p["decode_tokens"] for p in per) / horizon if horizon > 0 else 0.0,
            "mean_queue": sum(p["mean_queue"] for p in per),
            "max_queue": max(p["max_queue"] for p in per),
            "per_worker": per,
        }

    stages["pool" if sim.config.decode is None else "prefill"] = _pool(sim.prefill)
    if sim.kv:
        kv = [p.stats(horizon) for p in sim.kv]
        stages["kv_transfer"] = {
            "channels": len(kv),
            "served": sum(k["served"] for k in kv),
            "busy_s": sum(k["busy_s"] for k in kv),
            "utilization": sum(k["utilization"] for k in kv) / len(kv),
            "mean_queue": sum(k["mean_queue"] for k in kv),
            "max_queue": max(k["max_queue"] for k in kv),
        }
    if sim.decode:
        stages["decode"] = _pool(sim.decode)

    completed_out = sum(r.output_len for r in done)
    inflight_tok = sim.inflight_tokens()
    return {
        "requests": {
            "arrived": len(reqs),
            "completed": len(done),
            "in_flight": len(reqs) - len(done),
            "measured": len(measured),
            "warmup": warmup,
        },
        "horizon_s": horizon,
        "ttft_s": summarize(x for x in (ttft(r) for r in measured) if x is not None),
        "tpot_s": summarize(x for x in (tpot(r) for r in measured) if x is not None),
        "e2e_s": summarize(r.last_token - r.arrival for r in measured),  # type: ignore[operator]
        "throughput": {
            "window_s": span,
            "completed": len(window),
            "req_per_s": len(window) / span if span > 0 else 0.0,
            "input_tokens_per_s": in_tok / span if span > 0 else 0.0,
            "output_tokens_per_s": out_tok / span if span > 0 else 0.0,
        },
        "tokens": {
            "generated": sim.tokens_generated,
            "completed_output": completed_out,
            "in_flight_output": inflight_tok,
            "conserved": sim.tokens_generated == completed_out + inflight_tok,
        },
        "stages": stages,
        "oom_steps": sim.oom_steps,
        "events": sim.loop.n_events,
        "trace_spans_dropped": sim.tracer.dropped,
    }


def evaluate_slo(metrics: Mapping[str, Any], slo: Mapping[str, float]) -> dict[str, Any] | None:
    """``{"met": bool, "checks": [...]}``; keys ``<ttft|tpot|e2e>_<stat>_<s|ms>``."""
    if not slo:
        return None
    checks = []
    for key, limit in slo.items():
        m = _SLO_KEY.match(key)
        if not m:
            raise ValueError(f"unsupported SLO key {key!r} (expected <ttft|tpot|e2e>_<avg|p50|p90|p99>_<s|ms>)")
        metric, stat, unit = m.groups()
        value = metrics[f"{metric}_s"][stat]
        if value is not None and unit == "ms":
            value *= 1e3
        checks.append({"key": key, "limit": float(limit), "value": value,
                       "met": value is not None and value <= float(limit)})
    return {"met": all(c["met"] for c in checks), "checks": checks}


def inflection(points: Sequence[tuple[float, dict[str, Any] | None]]) -> float | None:
    """Largest sweep value whose SLO evaluation is met (``None`` if none / no SLO)."""
    met = [x for x, ev in points if ev is not None and ev["met"]]
    return max(met) if met else None


__all__ = [
    "REQUEST_FIELDS",
    "STATS",
    "evaluate_slo",
    "inflection",
    "percentile",
    "request_record",
    "run_metrics",
    "summarize",
    "tpot",
    "ttft",
]
