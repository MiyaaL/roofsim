"""Model frontends: offline torch.fx/FakeTensor, online vLLM/SGLang hook, declarative spec.

Importing this package never imports PyTorch; ``torch`` is loaded lazily by
``fx_capture`` / ``runtime_hook`` functions only.
"""

from roofsim.frontends.fx_capture import (
    CaptureError,
    CaptureReport,
    CaptureResult,
    capture_fx,
    capture_fx_to_simgraph,
    graph_module_to_simgraph,
)
from roofsim.frontends.layer_folding import find_repeated_blocks, fold_repeated_blocks
from roofsim.frontends.op_registry import CanonicalOpRegistry, OpMappingRule, default_registry
from roofsim.frontends.runtime_hook import RoofSimCaptureBackend, make_roofsim_compile_backend
from roofsim.frontends.spec_builder import SpecGraphBuilder

__all__ = [
    "CanonicalOpRegistry",
    "CaptureError",
    "CaptureReport",
    "CaptureResult",
    "OpMappingRule",
    "RoofSimCaptureBackend",
    "SpecGraphBuilder",
    "capture_fx",
    "capture_fx_to_simgraph",
    "default_registry",
    "find_repeated_blocks",
    "fold_repeated_blocks",
    "graph_module_to_simgraph",
    "make_roofsim_compile_backend",
]
