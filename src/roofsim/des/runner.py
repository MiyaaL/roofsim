"""High-level DES entry points: one run, a concurrency / rate sweep, and the
document-driven builder used by the ``roofsim des`` CLI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from roofsim.des.config import DESConfig, RequestSpec, build_config
from roofsim.des.engine import Simulator, Tracer
from roofsim.des.metrics import evaluate_slo, inflection, request_record, run_metrics
from roofsim.des.oracle import DEFAULT_BUCKET_BITS, MemoOracle

FORMAT_ID = "roofsim.des.v0.1"
DEFAULT_MIN_REQUESTS = 200


@dataclass
class DESRun:
    """One simulated sweep point: JSON-able ``point`` + optional trace."""

    point: dict[str, Any]
    trace: Tracer | None = None
    simulator: Simulator | None = field(default=None, repr=False)


def default_requests(concurrency: int | None) -> int:
    return max(DEFAULT_MIN_REQUESTS, 10 * int(concurrency or 1))


def run_point(
    config: DESConfig,
    oracle: MemoOracle,
    spec: RequestSpec,
    *,
    concurrency: int | None = None,
    rate: float | None = None,
    requests: int | None = None,
    duration: float | None = None,
    seed: int = 0,
    warmup: int = 0,
    record_trace: bool = False,
    include_requests: bool = True,
    keep_simulator: bool = False,
) -> DESRun:
    """Simulate one closed-loop (``concurrency``) or open-loop (``rate``) point."""
    if (concurrency is None) == (rate is None):
        raise ValueError("give exactly one of concurrency / rate")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    if requests is None and duration is None:
        requests = default_requests(concurrency)
    sim = Simulator(config, oracle, spec, seed=seed, record_trace=record_trace)
    if concurrency is not None:
        sim.run_closed_loop(int(concurrency), max_requests=requests, duration=duration)
        label = f"c={int(concurrency)}"
    else:
        sim.run_open_loop(float(rate), max_requests=requests, duration=duration)  # type: ignore[arg-type]
        label = f"rate={float(rate):g}"  # type: ignore[arg-type]
    metrics = run_metrics(sim, warmup)
    point: dict[str, Any] = {
        "label": label,
        "driver": sim.driver,
        "concurrency": sim.concurrency,
        "rate": sim.rate,
        "seed": int(seed),
        "max_requests": requests,
        "duration_s": duration,
        "metrics": metrics,
        "slo": evaluate_slo(metrics, spec.slo),
    }
    if include_requests:
        point["requests"] = [request_record(r, warmup) for r in sim.requests]
    return DESRun(point, sim.tracer if record_trace else None, sim if keep_simulator else None)


def run_sweep(
    config: DESConfig,
    oracle: MemoOracle,
    spec: RequestSpec,
    *,
    concurrencies: Sequence[int] | None = None,
    rates: Sequence[float] | None = None,
    requests: int | None = None,
    duration: float | None = None,
    seed: int = 0,
    warmup: int = 0,
    record_trace: bool = False,
    include_requests: bool = True,
) -> tuple[dict[str, Any], list[DESRun]]:
    """Run every sweep point (same seed each) and build the result document."""
    if concurrencies and rates:
        raise ValueError("sweep over concurrency or rate, not both")
    if rates:
        axis, values = "rate", [float(r) for r in rates]
    else:
        axis, values = "concurrency", [int(c) for c in (concurrencies or spec.concurrency_list or (1,))]
    runs = []
    for v in values:
        kw = {"concurrency": v} if axis == "concurrency" else {"rate": v}
        runs.append(run_point(
            config, oracle, spec, requests=requests, duration=duration, seed=seed, warmup=warmup,
            record_trace=record_trace, include_requests=include_requests, **kw,
        ))
    pts = [(v, r.point["slo"]) for v, r in zip(values, runs, strict=True)]
    doc = {
        "format": FORMAT_ID,
        "scenario": spec.name,
        "config": config.to_dict(),
        "request_spec": asdict(spec),
        "settings": {
            "seed": int(seed),
            "warmup": int(warmup),
            "requests": requests,
            "duration_s": duration,
            "bucket_bits": oracle.bucket_bits,
        },
        "sweep": {
            "axis": axis,
            "values": values,
            "slo": dict(spec.slo),
            "inflection": inflection(pts),
            "slo_met": [ev["met"] if ev else None for _, ev in pts],
        },
        "oracle": oracle.stats(),
        "runs": [r.point for r in runs],
    }
    return doc, runs


def select_scenario(workload: Mapping[str, Any], name: str | None) -> Mapping[str, Any]:
    scenarios = list(workload.get("scenarios") or [])
    if not scenarios:
        raise ValueError("workload has no scenarios")
    if name is None:
        return scenarios[0]
    for s in scenarios:
        if s.get("name") == name:
            return s
    raise LookupError(f"scenario {name!r} not found; choose from {[s.get('name') for s in scenarios]}")


def build_from_documents(
    graph: Any,
    topology: Any,
    deployment: Mapping[str, Any],
    workload: Mapping[str, Any],
    *,
    scenario: str | None = None,
    role: str | None = None,
    cost_mode: str | None = None,
    bucket_bits: int | None = DEFAULT_BUCKET_BITS,
    distribution: str = "fixed",
    jitter: float = 0.0,
) -> tuple[DESConfig, MemoOracle, RequestSpec]:
    """L1-backed ``(config, oracle, spec)`` from the four RoofSim documents."""
    from roofsim.cost.roofline import CostModelConfig
    from roofsim.engine.dag_scheduler import L1StepCostOracle

    config = build_config(topology, deployment, role=role)
    cm = CostModelConfig.from_deployment(deployment, **({"mode": cost_mode} if cost_mode else {}))
    oracle = MemoOracle(L1StepCostOracle(graph, topology, deployment, cm), bucket_bits)
    spec = RequestSpec.from_scenario(select_scenario(workload, scenario), distribution=distribution, jitter=jitter)
    return config, oracle, spec


__all__ = [
    "DEFAULT_MIN_REQUESTS",
    "DESRun",
    "FORMAT_ID",
    "build_from_documents",
    "default_requests",
    "run_point",
    "run_sweep",
    "select_scenario",
]
