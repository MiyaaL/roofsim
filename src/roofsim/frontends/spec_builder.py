"""Declarative Python/JSON Spec Builder constructing canonical SimGraphs (Milestone M1/M2)."""

from __future__ import annotations

from roofsim.ir.simgraph import LayerGroup, SimEdge, SimGraph, SimNode


class SpecGraphBuilder:
    """Ergonomic builder for constructing canonical SimGraph instances without PyTorch."""

    def __init__(self, graph_id: str, model_name: str = "") -> None:
        self._graph = SimGraph(
            graph_id=graph_id,
            model_name=model_name or graph_id,
            source_frontend="declarative_spec",
        )

    def add_layer_group(self, group: LayerGroup) -> SpecGraphBuilder:
        self._graph.layer_groups.append(group)
        return self

    def add_node(self, node: SimNode) -> SpecGraphBuilder:
        self._graph.nodes.append(node)
        return self

    def connect(self, src: str, dst: str, edge_kind: str = "tensor", tensor_name: str | None = None) -> SpecGraphBuilder:
        self._graph.edges.append(SimEdge(src=src, dst=dst, edge_kind=edge_kind, tensor_name=tensor_name))
        return self

    def build(self) -> SimGraph:
        errors = self._graph.validate()
        if errors:
            raise ValueError("Invalid SimGraph: " + "; ".join(errors))
        return self._graph
