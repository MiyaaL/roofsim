"""TP/DP/EP/PP/CP automatic sharding and collective/KV-transfer injection pass (Milestone M1-03)."""

from __future__ import annotations

from typing import Any

from roofsim.ir.simgraph import SimGraph
from roofsim.passes.base import GraphPass


class ParallelismShardingPass(GraphPass):
    name = "parallelism_sharding_pass"

    def run(self, graph: SimGraph, context: dict[str, Any]) -> SimGraph:
        raise NotImplementedError("ParallelismShardingPass is scheduled for Milestone M1-03.")
