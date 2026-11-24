"""Base abstractions for RoofSim graph passes (Milestone M1-03)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from roofsim.ir.simgraph import SimGraph


class GraphPass(ABC):
    name: str = "base_pass"

    @abstractmethod
    def run(self, graph: SimGraph, context: dict[str, Any]) -> SimGraph:
        """Transform a SimGraph and return the lowered SimGraph."""


class PassPipeline:
    def __init__(self, passes: list[GraphPass] | None = None) -> None:
        self.passes: list[GraphPass] = list(passes or [])

    def add(self, graph_pass: GraphPass) -> PassPipeline:
        self.passes.append(graph_pass)
        return self

    def run(self, graph: SimGraph, context: dict[str, Any] | None = None) -> SimGraph:
        ctx = context or {}
        current = graph
        for p in self.passes:
            current = p.run(current, ctx)
        return current
