"""Offline zero-GPU FakeTensor + torch.fx / torch.export capture frontend (Milestone M2-02)."""

from __future__ import annotations

from typing import Any

from roofsim.frontends.op_registry import CanonicalOpRegistry
from roofsim.ir.simgraph import SimGraph


def capture_fx_to_simgraph(
    module: Any,
    example_inputs: tuple[Any, ...],
    *,
    graph_id: str = "fx_captured",
    registry: CanonicalOpRegistry | None = None,
    dynamic_shapes: dict[str, Any] | None = None,
) -> SimGraph:
    """Trace a PyTorch nn.Module under FakeTensorMode into a canonical SimGraph.

    Implemented in Milestone M2-02; requires optional dependency ``roofsim[fx]``.
    """
    raise NotImplementedError("Offline FakeTensor + torch.fx capture is scheduled for Milestone M2-02.")
