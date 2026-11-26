"""Shared flattening of simulation results into rows (used by every exporter).

Exporters accept a sequence of :class:`~roofsim.engine.sweep.SimulationRecord`
or bare :class:`~roofsim.engine.dag_scheduler.StepSimulationResult` objects;
:func:`as_records` normalises both.

Per-op derived columns
----------------------
* ``bytes = hbm_weight_bytes + hbm_act_kv_bytes`` (per rank, per layer);
* ``arithmetic_intensity = flops / bytes`` (FLOP/byte; ``None`` when no bytes);
* ``achieved_tflops = flops / t_layer_ms / 1e9`` (TFLOP/s; ``None`` when ``t = 0``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from roofsim.cost.roofline import BOUND_TYPES, OpCostResult
from roofsim.engine.dag_scheduler import StepSimulationResult
from roofsim.engine.sweep import STATUS_OK, SimulationRecord

SUMMARY_COLUMNS: tuple[str, ...] = (
    "point_index",
    "scenario",
    "role",
    "phase",
    "status",
    "error",
    "mode",
    "chip",
    "evaluation",
    "step_ms",
    "dominant_bottleneck",
    "compute_bound_ms",
    "hbm_bound_ms",
    "comm_bound_ms",
    "launch_bound_ms",
    "hbm_peak_gb",
    "hbm_capacity_gb",
    "oom",
    "B",
    "S_new",
    "S_ctx",
    "ttft_ms",
    "tpot_ms",
    "tokens_per_s",
    "tokens_per_s_per_gpu",
    "n_gpus",
    "role_tokens_per_s",
    "role_hourly_cost_cny",
    "utilization",
    "cny_per_m_tokens",
    "slo_pass",
    "n_ops",
)

OP_COLUMNS: tuple[str, ...] = (
    "point_index",
    "scenario",
    "role",
    "phase",
    "node_id",
    "name",
    "op_type",
    "layer_group_id",
    "repeat",
    "bound_type",
    "t_layer_ms",
    "t_total_ms",
    "t_compute_ms",
    "t_hbm_ms",
    "t_comm_ms",
    "t_launch_ms",
    "flops",
    "hbm_weight_bytes",
    "hbm_act_kv_bytes",
    "comm_bytes",
    "arithmetic_intensity",
    "achieved_tflops",
    "compute_dtype",
    "effective_compute_dtype",
    "requires_dequant",
    "eta_compute",
    "eta_hbm",
    "comm_sm_fraction",
    "collective_algorithm",
    "n_members",
)

PARAM_PREFIX = "param:"


def as_records(results: Iterable[SimulationRecord | StepSimulationResult]) -> list[SimulationRecord]:
    out: list[SimulationRecord] = []
    for r in results:
        if isinstance(r, SimulationRecord):
            out.append(r)
        elif isinstance(r, StepSimulationResult):
            out.append(
                SimulationRecord(
                    scenario=r.scenario_name,
                    role=r.role or "",
                    phase=r.phase,
                    metrics={
                        "step_ms": r.total_step_ms,
                        "dominant_bottleneck": r.dominant_bottleneck,
                        "hbm_peak_gb": r.hbm_peak_gb,
                        "hbm_capacity_gb": r.hbm_capacity_gb,
                        "oom": r.oom,
                    },
                    result=r,
                )
            )
        else:
            raise TypeError(f"Cannot export object of type {type(r).__name__}")
    return out


def is_sweep(records: Sequence[SimulationRecord]) -> bool:
    return any(r.point_index is not None for r in records)


def param_keys(records: Sequence[SimulationRecord]) -> list[str]:
    keys: list[str] = []
    for r in records:
        for k in r.params:
            if k not in keys:
                keys.append(k)
    return keys


def summary_columns(records: Sequence[SimulationRecord]) -> list[str]:
    return list(SUMMARY_COLUMNS) + [PARAM_PREFIX + k for k in param_keys(records)]


def summary_row(rec: SimulationRecord) -> dict[str, Any]:
    res = rec.result
    m = rec.metrics
    row: dict[str, Any] = dict.fromkeys(SUMMARY_COLUMNS)
    row.update(
        point_index=rec.point_index,
        scenario=rec.scenario,
        role=rec.role,
        phase=rec.phase,
        status=rec.status,
        error=rec.error,
        mode=rec.mode,
    )
    for k in SUMMARY_COLUMNS:
        if k in m and not isinstance(m[k], dict):
            row[k] = m[k]
    if res is not None:
        row.update(
            chip=res.chip_name,
            evaluation=res.evaluation,
            step_ms=res.total_step_ms,
            dominant_bottleneck=res.dominant_bottleneck,
            compute_bound_ms=res.compute_bound_ms,
            hbm_bound_ms=res.hbm_bound_ms,
            comm_bound_ms=res.comm_bound_ms,
            launch_bound_ms=res.launch_bound_ms,
            hbm_peak_gb=res.hbm_peak_gb,
            hbm_capacity_gb=res.hbm_capacity_gb,
            oom=res.oom,
            n_ops=len(res.op_results),
        )
    for k, v in rec.params.items():
        row[PARAM_PREFIX + k] = v
    return row


def result_to_rows(results: Iterable[SimulationRecord | StepSimulationResult]) -> list[dict[str, Any]]:
    """One summary row per result / sweep point (columns: :func:`summary_columns`)."""
    records = as_records(results)
    cols = summary_columns(records)
    return [{c: summary_row(r).get(c) for c in cols} for r in records]


def op_metrics(op: OpCostResult) -> dict[str, Any]:
    nbytes = op.hbm_weight_bytes + op.hbm_act_kv_bytes
    return {
        "arithmetic_intensity": op.flops / nbytes if nbytes > 0 else None,
        "achieved_tflops": op.flops / op.t_layer_ms / 1e9 if op.t_layer_ms > 0 else None,
    }


def op_row(rec: SimulationRecord, op: OpCostResult) -> dict[str, Any]:
    row: dict[str, Any] = {
        "point_index": rec.point_index,
        "scenario": rec.scenario,
        "role": rec.role,
        "phase": rec.phase,
    }
    for k in OP_COLUMNS[4:]:
        if hasattr(op, k):
            row[k] = getattr(op, k)
    row.update(op_metrics(op))
    row["n_members"] = len(op.members)
    return {c: row.get(c) for c in OP_COLUMNS}


def op_rows(results: Iterable[SimulationRecord | StepSimulationResult]) -> list[dict[str, Any]]:
    """One row per op per (successful) result."""
    rows: list[dict[str, Any]] = []
    for rec in as_records(results):
        if rec.result is None:
            continue
        rows.extend(op_row(rec, op) for op in rec.result.op_results)
    return rows


def top_ops(rec: SimulationRecord, n: int) -> list[OpCostResult]:
    if rec.result is None:
        return []
    ops = sorted(rec.result.op_results, key=lambda o: (-o.t_total_ms, o.node_id))
    return ops[: max(n, 0)]


def ok_records(records: Sequence[SimulationRecord]) -> list[SimulationRecord]:
    return [r for r in records if r.status == STATUS_OK and r.result is not None]


__all__ = [
    "BOUND_TYPES",
    "OP_COLUMNS",
    "PARAM_PREFIX",
    "SUMMARY_COLUMNS",
    "as_records",
    "is_sweep",
    "ok_records",
    "op_metrics",
    "op_row",
    "op_rows",
    "param_keys",
    "result_to_rows",
    "summary_columns",
    "summary_row",
    "top_ops",
]
