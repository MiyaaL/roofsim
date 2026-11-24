"""Runtime fusion presets and JSON custom fusion patch pass (Milestone M1-03)."""

from __future__ import annotations

from typing import Any

from roofsim.ir.simgraph import SimGraph
from roofsim.passes.base import GraphPass


class FusionPass(GraphPass):
    name = "fusion_pass"

    def run(self, graph: SimGraph, context: dict[str, Any]) -> SimGraph:
        raise NotImplementedError("FusionPass (presets + graph_patch.json) is scheduled for Milestone M1-03.")
