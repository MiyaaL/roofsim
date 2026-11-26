"""Pluggable graph transformation passes (fusion, graph_patch, parallelism sharding)."""

from roofsim.passes.base import GraphPass, PassPipeline, ShapeSpecializationPass
from roofsim.passes.fusion import (
    FusionPass,
    FusionPreset,
    get_fusion_preset,
    list_fusion_presets,
    register_fusion_preset,
)
from roofsim.passes.pipeline import default_pipeline, lower_graph
from roofsim.passes.sharding import ParallelismShardingPass

__all__ = [
    "FusionPass",
    "FusionPreset",
    "GraphPass",
    "ParallelismShardingPass",
    "PassPipeline",
    "ShapeSpecializationPass",
    "default_pipeline",
    "get_fusion_preset",
    "list_fusion_presets",
    "lower_graph",
    "register_fusion_preset",
]
