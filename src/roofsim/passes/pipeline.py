"""Standard lowering pipeline: specialization -> fusion -> parallelism sharding."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from roofsim.ir.simgraph import SimGraph
from roofsim.passes.base import PassPipeline, ShapeSpecializationPass
from roofsim.passes.fusion import FusionPass
from roofsim.passes.sharding import ParallelismShardingPass


def default_pipeline() -> PassPipeline:
    return PassPipeline([ShapeSpecializationPass(), FusionPass(), ParallelismShardingPass()])


def lower_graph(
    graph: SimGraph,
    deployment: Mapping[str, Any],
    role: str | None,
    *,
    bindings: Mapping[str, int] | None = None,
    topology: Any = None,
    graph_patch: Mapping[str, Any] | None = None,
) -> SimGraph:
    """Lower a folded ``graph`` for one deployment ``role`` (input is never mutated)."""
    context: dict[str, Any] = {"deployment": dict(deployment), "role": role}
    if bindings:
        context["bindings"] = dict(bindings)
    if topology is not None:
        context["topology"] = topology
    if graph_patch is not None:
        context["graph_patch"] = dict(graph_patch)
    return default_pipeline().run(graph, context)
