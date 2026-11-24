"""L1 multi-resource DAG critical-path scheduler contracts (Milestone M1-04)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from roofsim.cost.roofline import OpCostResult


@dataclass
class StepSimulationResult:
    scenario_name: str
    phase: str
    total_step_ms: float
    compute_bound_ms: float
    hbm_bound_ms: float
    comm_bound_ms: float
    launch_bound_ms: float
    dominant_bottleneck: str
    hbm_peak_gb: float
    hbm_capacity_gb: float
    oom: bool
    op_results: list[OpCostResult] = field(default_factory=list)
    trace_events: list[dict[str, Any]] = field(default_factory=list)
