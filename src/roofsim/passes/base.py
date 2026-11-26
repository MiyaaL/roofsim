"""Base abstractions for RoofSim graph passes (Milestone M1-03)."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from typing import Any

from roofsim.ir.simgraph import OpType, SimGraph, SimNode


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


def _specialize_members(node_dict: dict[str, Any], bindings: dict[str, int]) -> None:
    members = node_dict.get("attributes", {}).get("members")
    if node_dict.get("op_type") != "fused_supernode" or not isinstance(members, list):
        return
    tmp = SimGraph(graph_id="__members__", nodes=[SimNode.from_dict(m) for m in members])
    specialized = tmp.specialize(bindings)
    new_members = [n.to_dict() for n in specialized.nodes]
    for m in new_members:
        _specialize_members(m, bindings)
    node_dict["attributes"]["members"] = new_members


class ShapeSpecializationPass(GraphPass):
    """Bind symbolic dimensions from ``context['bindings']`` (no-op without bindings).

    Thin wrapper over :meth:`SimGraph.specialize`; members recorded inside
    ``fused_supernode`` attributes are specialized too.
    """

    name = "shape_specialization_pass"

    def run(self, graph: SimGraph, context: dict[str, Any]) -> SimGraph:
        bindings = context.get("bindings")
        if not bindings:
            return copy.deepcopy(graph)
        out = graph.specialize(bindings)
        effective = {
            k: v for k, v in out.symbolic_dims.items() if isinstance(v, int) and not isinstance(v, bool)
        }
        for node in out.nodes:
            if node.op_type is OpType.FUSED_SUPERNODE:
                data = {"op_type": "fused_supernode", "attributes": node.attributes}
                _specialize_members(data, effective)
        return out
