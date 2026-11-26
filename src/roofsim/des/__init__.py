"""Phase 2 request-level discrete-event simulator (Milestone M4-02).

Pure standard library and deterministic (seeded ``random.Random``, event heap
ordered by ``(time, sequence)``).  Step latencies come from any object
implementing :class:`roofsim.engine.des_interface.StepCostOracle` — typically
:class:`roofsim.engine.dag_scheduler.L1StepCostOracle`.  See ``docs/DES.md``.
"""

from roofsim.des.config import (
    DESConfig,
    GatewayParams,
    PoolParams,
    RequestSpec,
    TokenizerParams,
    build_config,
)
from roofsim.des.engine import Request, Simulator
from roofsim.des.events import EventLoop
from roofsim.des.metrics import evaluate_slo, inflection, percentile, run_metrics, summarize
from roofsim.des.oracle import DEFAULT_BUCKET_BITS, MemoOracle, StepCost, quantize
from roofsim.des.runner import (
    FORMAT_ID,
    DESRun,
    build_from_documents,
    run_point,
    run_sweep,
    select_scenario,
)

__all__ = [
    "DEFAULT_BUCKET_BITS",
    "DESConfig",
    "DESRun",
    "EventLoop",
    "FORMAT_ID",
    "GatewayParams",
    "MemoOracle",
    "PoolParams",
    "Request",
    "RequestSpec",
    "Simulator",
    "StepCost",
    "TokenizerParams",
    "build_config",
    "build_from_documents",
    "evaluate_slo",
    "inflection",
    "percentile",
    "quantize",
    "run_metrics",
    "run_point",
    "run_sweep",
    "select_scenario",
    "summarize",
]
