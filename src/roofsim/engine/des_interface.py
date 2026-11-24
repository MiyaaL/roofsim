"""Phase 2 Discrete-Event Simulation (DES) extension interface (Milestone M4-02).

Reserves a stable contract so Phase 2 request-level queueing (Gateway -> Tokenizer ->
Continuous Batching / Chunked Prefill / Radix Cache -> P/D Transfer) can query the L1
DAG engine without refactoring core IR or cost equations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from roofsim.engine.dag_scheduler import StepSimulationResult


@dataclass
class BatchStepState:
    phase: str  # "prefill" | "decode" | "mixed"
    active_tokens: int
    context_tokens: int
    batch_size: int
    prefix_hit_tokens: int = 0


class StepCostOracle(Protocol):
    """Protocol implemented by the L1 engine and consumed by the Phase 2 DES simulator."""

    def estimate_step(self, role: str, state: BatchStepState) -> StepSimulationResult:
        """Estimate single-step latency, memory, and bottleneck for a given batch state."""
        ...
