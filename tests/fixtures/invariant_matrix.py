"""Simulation-level invariant matrix helpers (Milestone M2-04b, Issue #33; Agent B / QA).

The structural matrix (#7) proves that the four mini models, the four chips and
the TP / EP / P-D deployments *exist*.  This module drives them through the
public simulation entry points and provides the shared machinery for the
``tests/test_invariant_matrix_*.py`` suites:

* the matrix axes ``MODELS x CHIPS x STRATEGIES x PHASES x PRESETS x MODES``;
* deployment, binding and topology builders (resource scaling, capacity and
  efficiency overrides) -- every expectation is derived from the chip tables in
  :mod:`fixtures.hardware_matrix`, never from hard-coded step times;
* :func:`resource_ratio_bounds`: the cross-chip "sandwich" that bounds the
  step-time ratio of two chips by their per-resource capability ratios;
* :class:`CoverageTracker`: enumerates the full cross product and reports every
  ``(model, chip, strategy, phase)`` cell that was never exercised.

Pure standard library (no torch).
"""

from __future__ import annotations

import copy
import itertools
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from math import lcm
from typing import Any

from roofsim.cost.calibration import MODE_CALIBRATED, MODE_IDEAL
from roofsim.cost.roofline import CostModelConfig, OpCostResult, kv_cache_inputs
from roofsim.engine.dag_scheduler import L1StepCostOracle, StepSimulationResult, simulate_step
from roofsim.engine.des_interface import BatchStepState
from roofsim.hardware.topology import ClusterTopology
from roofsim.ir.simgraph import OpType, SimGraph

from . import hardware_matrix, parallelism_matrix
from . import models as model_fixtures

# --------------------------------------------------------------------------- #
# Matrix axes                                                                 #
# --------------------------------------------------------------------------- #
MODELS: tuple[str, ...] = tuple(model_fixtures.FIXTURES)
CHIPS: tuple[str, ...] = hardware_matrix.REQUIRED_CHIPS
#: ``colocated_tp1`` is the degree-1 baseline (every parallel degree == 1).
STRATEGIES: tuple[str, ...] = ("TP", "EP", "P-D", "colocated_tp1")
PHASES: tuple[str, ...] = ("prefill", "decode")
PRESETS: tuple[str, ...] = ("none", "vllm_default", "deepep_unfused", "sglang_megamoe")
MODES: tuple[str, ...] = (MODE_IDEAL, MODE_CALIBRATED)
MOE_MODELS: frozenset[str] = frozenset({"mini_sparse_moe", "mini_mla_sparse"})
DENSE_MODELS: frozenset[str] = frozenset({"mini_dense_gqa"})
HOPPER_CHIPS: tuple[str, ...] = tuple(
    c for c in CHIPS if hardware_matrix.CHIP_PROFILES[c]["architecture"].startswith("hopper")
)

#: Efficiency model of the canonical matrix topologies.  ``roofline_ideal``
#: ignores it (eta = 1); ``calibrated`` applies it, so the mode axis is live.
CALIBRATED_EFFICIENCY: dict[str, float] = {"default_compute_eff": 0.8, "default_hbm_eff": 0.9}

#: Canonical workload points.  Prefill is a long single-sequence chunk; decode
#: is one new token for a moderate batch over a long cached context.
WORKLOAD_POINTS: dict[str, dict[str, int]] = {
    "prefill": {"B": 1, "S_new": 4096, "S_ctx": 4096},
    "decode": {"B": 16, "S_new": 1, "S_ctx": 4096},
}

#: Symbols a model needs beyond ``B / S_new / S_ctx``.  ``M_vis`` is the number
#: of vision tokens of one 336x336 image at patch size 14: ``(336 // 14) ** 2``.
VISION_TOKENS_PER_IMAGE = (336 // 14) ** 2
EXTRA_BINDINGS: dict[str, dict[str, int]] = {"mini_vlm": {"M_vis": VISION_TOKENS_PER_IMAGE}}


def full_cross_product() -> Iterator[tuple[str, str, str, str, str, str]]:
    """Every ``(model, chip, strategy, phase, preset, mode)`` point of the matrix."""
    return itertools.product(MODELS, CHIPS, STRATEGIES, PHASES, PRESETS, MODES)


def cells() -> Iterator[tuple[str, str, str, str]]:
    """Every ``(model, chip, strategy, phase)`` coverage cell."""
    return itertools.product(MODELS, CHIPS, STRATEGIES, PHASES)


# --------------------------------------------------------------------------- #
# Graphs                                                                      #
# --------------------------------------------------------------------------- #
_GRAPHS: dict[str, SimGraph] = {}


def graph(model: str) -> SimGraph:
    """Cached canonical SimGraph of ``model`` (the engine never mutates its input)."""
    if model not in _GRAPHS:
        _GRAPHS[model] = model_fixtures.get_fixture(model).build_simgraph()
    return _GRAPHS[model]


def cast_precision(g: SimGraph, src: str = "fp4", dst: str = "fp8") -> SimGraph:
    """Copy of ``g`` with every ``src`` tensor dtype / compute dtype replaced by ``dst``."""

    def fix(node: dict[str, Any]) -> None:
        if node.get("compute_dtype") == src:
            node["compute_dtype"] = dst
        for key in ("inputs", "outputs", "weights"):
            for tensor in node.get(key) or []:
                if tensor.get("dtype") == src:
                    tensor["dtype"] = dst
        for member in (node.get("attributes") or {}).get("members") or []:
            fix(member)

    data = g.to_dict()
    for node in data["nodes"]:
        fix(node)
    return SimGraph.from_dict(data)


def declares_kv_cache(g: SimGraph) -> bool:
    """True when some attention node declares a KV-cache input (see Issue #38)."""
    return any(n.op_type is OpType.ATTENTION and kv_cache_inputs(n) for n in g.nodes)


def prefill_only_groups(g: SimGraph) -> set[str]:
    return {grp.group_id for grp in g.layer_groups if "decode" not in grp.active_in_phases}


# --------------------------------------------------------------------------- #
# Deployments                                                                 #
# --------------------------------------------------------------------------- #
def colocated_deployment(*, tp: int = 1, ep: int = 1, node: str = "node-0") -> dict[str, Any]:
    """Single ``worker`` role on ``lcm(tp, ep)`` GPUs of ``node`` (degree-1 baseline by default)."""
    dep = parallelism_matrix.build_tp_deployment()
    n = lcm(tp, ep)
    dep["deployment_id"] = f"colocated-tp{tp}-ep{ep}"
    dep["roles"]["worker"].update(node_bindings=[f"{node}:0-{n - 1}"], tp=tp, ep=ep)
    dep["fusions"].update(preset="none", enable_comm_sm_contention=False)
    return dep


def strategy_deployment(strategy: str, preset: str | None = None, **fusions: Any) -> dict[str, Any]:
    """Fresh deployment for ``strategy``; ``preset`` / ``fusions`` override ``deployment.fusions``."""
    if strategy == "TP":
        dep = parallelism_matrix.build_tp_deployment()
    elif strategy == "EP":
        dep = parallelism_matrix.build_ep_deployment()
    elif strategy == "P-D":
        dep = parallelism_matrix.build_pd_deployment()
    elif strategy == "colocated_tp1":
        dep = colocated_deployment()
    else:
        raise KeyError(f"unknown strategy {strategy!r}")
    if preset is not None:
        dep["fusions"]["preset"] = preset
    dep["fusions"].update(fusions)
    return dep


def role_for(strategy: str, phase: str) -> str:
    """The deployment role that runs ``phase`` (P-D: the role named like the phase)."""
    return phase if strategy == "P-D" else "worker"


# --------------------------------------------------------------------------- #
# Bindings (through the public L1StepCostOracle binding contract)             #
# --------------------------------------------------------------------------- #
def batch_state(phase: str, B: int, S_new: int, S_ctx: int) -> BatchStepState:
    return BatchStepState(phase=phase, active_tokens=S_new, context_tokens=S_ctx, batch_size=B)


def oracle(
    model: str,
    topology: ClusterTopology,
    deployment: Mapping[str, Any],
    config: CostModelConfig | None = None,
    *,
    g: SimGraph | None = None,
    extra: Mapping[str, int] | None = None,
) -> L1StepCostOracle:
    merged = {**EXTRA_BINDINGS.get(model, {}), **dict(extra or {})}
    return L1StepCostOracle(g or graph(model), topology, deployment, config, extra_bindings=merged)


def bindings_for(
    model: str,
    phase: str,
    *,
    g: SimGraph | None = None,
    extra: Mapping[str, int] | None = None,
    **point: int,
) -> dict[str, int]:
    """Concrete bindings for ``model`` at the canonical ``phase`` point (overridable)."""
    p = {**WORKLOAD_POINTS[phase], **point}
    o = oracle(model, None, {}, g=g, extra=extra)  # type: ignore[arg-type]
    return o.bindings_for(batch_state(phase, p["B"], p["S_new"], p["S_ctx"]))


# --------------------------------------------------------------------------- #
# Topologies                                                                  #
# --------------------------------------------------------------------------- #
def chip_topology_dict(
    chip: str,
    *,
    pflops_scale: float = 1.0,
    hbm_bw_scale: float = 1.0,
    link_bw_scale: float = 1.0,
    capacity_gb: float | None = None,
    efficiency: Mapping[str, float] | None = None,
    launch_overhead_us: float | None = None,
) -> dict[str, Any]:
    """Schema-shaped single-node 8-GPU topology for ``chip`` with optional resource edits."""
    topo = copy.deepcopy(hardware_matrix.build_chip_matrix()[chip])
    prof = topo["chip_profiles"][chip]
    prof["compute_pflops"] = {k: v * pflops_scale for k, v in prof["compute_pflops"].items()}
    prof["hbm"]["bandwidth_tbps"] *= hbm_bw_scale
    if capacity_gb is not None:
        prof["hbm"]["capacity_gb"] = capacity_gb
    if efficiency is not None:
        prof["efficiency_model"].update(efficiency)
    if launch_overhead_us is not None:
        prof["launch_overhead_us"] = launch_overhead_us
    scale_link_bandwidth(topo, link_bw_scale)
    return topo


def scale_link_bandwidth(topo: dict[str, Any], factor: float) -> dict[str, Any]:
    """In place: scale every intra-node fabric and every cluster link bandwidth by ``factor``."""
    for node_profile in topo["node_profiles"].values():
        node_profile["intra_node_fabric"]["unidir_tbps"] *= factor
    for link in topo["cluster_links"]:
        link["bandwidth_gbps"] *= factor
    return topo


def scale_oversubscription(topo: dict[str, Any], factor: float) -> dict[str, Any]:
    """In place: multiply every cluster link's oversubscription ratio by ``factor``."""
    for link in topo["cluster_links"]:
        link["oversubscription"] = float(link.get("oversubscription", 1.0) or 1.0) * factor
    return topo


_TOPOLOGIES: dict[tuple[str, bool], ClusterTopology] = {}


def chip_topology(chip: str, *, calibrated: bool = True, **edits: Any) -> ClusterTopology:
    """Topology for ``chip``; the canonical ones (no edits) are cached.

    ``calibrated=True`` installs :data:`CALIBRATED_EFFICIENCY` (eta < 1) so the
    ``calibrated`` mode differs from ``roofline_ideal``; ``False`` keeps eta = 1.
    """
    if edits:
        if calibrated:
            edits.setdefault("efficiency", CALIBRATED_EFFICIENCY)
        return ClusterTopology.from_dict(chip_topology_dict(chip, **edits))
    key = (chip, calibrated)
    if key not in _TOPOLOGIES:
        eff = CALIBRATED_EFFICIENCY if calibrated else None
        _TOPOLOGIES[key] = ClusterTopology.from_dict(chip_topology_dict(chip, efficiency=eff))
    return _TOPOLOGIES[key]


# --------------------------------------------------------------------------- #
# Simulation entry point used by every invariant                              #
# --------------------------------------------------------------------------- #
_RESULTS: dict[tuple[Any, ...], StepSimulationResult] = {}


def simulate_cell(
    model: str,
    chip: str,
    strategy: str,
    phase: str,
    *,
    preset: str = "none",
    mode: str = MODE_IDEAL,
    evaluation: str = "auto",
    extra: Mapping[str, int] | None = None,
    topology: ClusterTopology | None = None,
    deployment: Mapping[str, Any] | None = None,
    g: SimGraph | None = None,
    **point: int,
) -> StepSimulationResult:
    """``simulate_step`` for one matrix point (memoised when no object override is given).

    ``point`` overrides the canonical ``B`` / ``S_new`` / ``S_ctx`` of the phase.
    """
    canonical = topology is None and deployment is None and g is None
    key = (
        model, chip, strategy, phase, preset, mode, evaluation,
        tuple(sorted((extra or {}).items())), tuple(sorted(point.items())),
    )
    if canonical and key in _RESULTS:
        return _RESULTS[key]
    dep = deployment if deployment is not None else strategy_deployment(strategy, preset)
    topo = topology if topology is not None else chip_topology(chip)
    config = CostModelConfig.from_deployment(dep, mode=mode)
    b = bindings_for(model, phase, g=g, extra=extra, **point)
    result = simulate_step(
        g or graph(model), topo, dep, role_for(strategy, phase), phase, b, config,
        evaluation=evaluation,
    )
    if canonical:
        _RESULTS[key] = result
    return result


def iter_ops(ops: Iterable[OpCostResult]) -> Iterator[OpCostResult]:
    """Every op result and, recursively, every fused member."""
    for op in ops:
        yield op
        yield from iter_ops(op.members)


def ops_by_id(result: StepSimulationResult) -> dict[str, OpCostResult]:
    return {op.node_id: op for op in result.op_results}


def total(result: StepSimulationResult, attr: str, op_types: Iterable[str] | None = None) -> float:
    """Σ ``attr * repeat`` over top-level ops (optionally filtered by ``op_type``)."""
    wanted = set(op_types) if op_types is not None else None
    return sum(
        getattr(op, attr) * op.repeat
        for op in result.op_results
        if wanted is None or op.op_type in wanted
    )


# --------------------------------------------------------------------------- #
# Cross-chip resource ratios (derived from the chip tables)                   #
# --------------------------------------------------------------------------- #
def _fabric(chip: str) -> Mapping[str, Any]:
    profiles = hardware_matrix.build_chip_matrix()[chip]["node_profiles"]
    return next(iter(profiles.values()))["intra_node_fabric"]


def resource_ratios(
    chip_a: str, chip_b: str, dtypes: Iterable[str], *, launch: bool = False
) -> dict[str, float]:
    """Per-resource factor ``t_a / t_b`` for identical work on ``chip_a`` vs ``chip_b``.

    Throughput resources contribute ``capacity_b / capacity_a`` (compute per
    requested dtype through the dequant fallback, HBM bandwidth, intra-node
    fabric bandwidth); latency resources contribute ``latency_a / latency_b``
    (fabric alpha and, when enabled, the launch floor).
    """
    pa = hardware_matrix.CHIP_PROFILES[chip_a]
    pb = hardware_matrix.CHIP_PROFILES[chip_b]
    out: dict[str, float] = {}
    for dtype in sorted(set(dtypes)):
        ca = hardware_matrix.effective_compute_pflops(pa, dtype)
        cb = hardware_matrix.effective_compute_pflops(pb, dtype)
        out[f"compute:{dtype}"] = cb / ca
    out["hbm_bw"] = pb["hbm"]["bandwidth_tbps"] / pa["hbm"]["bandwidth_tbps"]
    fa, fb = _fabric(chip_a), _fabric(chip_b)
    out["fabric_bw"] = fb["unidir_tbps"] / fa["unidir_tbps"]
    out["fabric_alpha"] = fa["latency_us"] / fb["latency_us"]
    if launch:
        out["launch"] = pa["launch_overhead_us"] / pb["launch_overhead_us"]
    return out


def resource_ratio_bounds(
    chip_a: str, chip_b: str, dtypes: Iterable[str], *, launch: bool = False
) -> tuple[float, float]:
    """``(lo, hi)`` with ``lo <= step_a / step_b <= hi`` for the same model and deployment.

    Every op bound is linear in exactly one resource, the op time is a ``max``
    of bounds and the makespan is monotone and positively homogeneous in the op
    durations, so the step-time ratio is sandwiched by the extreme per-resource
    ratios.
    """
    ratios = resource_ratios(chip_a, chip_b, dtypes, launch=launch).values()
    return min(ratios), max(ratios)


def compute_dtypes(result: StepSimulationResult) -> set[str]:
    """Requested compute dtypes of every op (and member) that performs FLOPs."""
    return {op.compute_dtype for op in iter_ops(result.op_results) if op.flops > 0 and op.compute_dtype}


def dominates(chip_a: str, chip_b: str, dtypes: Iterable[str]) -> bool:
    """``chip_a`` is at least as capable as ``chip_b`` on every resource (so never slower)."""
    return resource_ratio_bounds(chip_a, chip_b, dtypes)[1] <= 1.0


# --------------------------------------------------------------------------- #
# Coverage accounting                                                         #
# --------------------------------------------------------------------------- #
class CoverageTracker:
    """Counts exercised matrix points and reports the cells / points never hit."""

    def __init__(self) -> None:
        self.hits: Counter[tuple[str, str, str, str, str, str]] = Counter()

    def record(self, model: str, chip: str, strategy: str, phase: str, preset: str, mode: str) -> None:
        self.hits[(model, chip, strategy, phase, preset, mode)] += 1

    def without(self, *point: str) -> CoverageTracker:
        """Copy with every hit matching the ``point`` prefix removed (omission probe)."""
        clone = CoverageTracker()
        clone.hits = Counter({k: v for k, v in self.hits.items() if k[: len(point)] != point})
        return clone

    def missing_cells(self) -> list[tuple[str, str, str, str]]:
        hit = {k[:4] for k in self.hits}
        return [c for c in cells() if c not in hit]

    def missing_points(self) -> list[tuple[str, str, str, str, str, str]]:
        return [p for p in full_cross_product() if p not in self.hits]

    def validate(self) -> list[str]:
        """Empty list == the whole cross product was exercised."""
        errors: list[str] = []
        missing = self.missing_cells()
        if missing:
            errors.append(f"{len(missing)} (model, chip, strategy, phase) cell(s) never exercised: {missing[:8]}")
        points = self.missing_points()
        if points:
            errors.append(f"{len(points)} matrix point(s) never exercised: {points[:8]}")
        return errors

    def render_table(self, annotations: Mapping[str, str] | None = None) -> str:
        """Compact ``model / strategy x chip`` table of ``prefill/decode`` point counts."""
        per_phase = len(PRESETS) * len(MODES)
        width = max(len(f"{m} / {s}") for m in MODELS for s in STRATEGIES)
        head = f"{'model / strategy':<{width}} | " + " | ".join(f"{c:^9}" for c in CHIPS)
        lines = [
            f"coverage: P/D = exercised (preset x mode) points per phase, full = {per_phase}",
            head,
            "-" * len(head),
        ]
        for m, s in itertools.product(MODELS, STRATEGIES):
            row = []
            for c in CHIPS:
                p = sum(v > 0 for k, v in self.hits.items() if k[:4] == (m, c, s, "prefill"))
                d = sum(v > 0 for k, v in self.hits.items() if k[:4] == (m, c, s, "decode"))
                row.append(f"{p:>2}/{d:<2}".center(9))
            label = f"{m} / {s}"
            note = f"  {annotations[m]}" if annotations and m in annotations and s == STRATEGIES[0] else ""
            lines.append(f"{label:<{width}} | " + " | ".join(row) + note)
        return "\n".join(lines)


__all__ = [
    "CALIBRATED_EFFICIENCY",
    "CHIPS",
    "DENSE_MODELS",
    "EXTRA_BINDINGS",
    "HOPPER_CHIPS",
    "MODELS",
    "MODES",
    "MOE_MODELS",
    "PHASES",
    "PRESETS",
    "STRATEGIES",
    "WORKLOAD_POINTS",
    "CoverageTracker",
    "batch_state",
    "bindings_for",
    "cast_precision",
    "cells",
    "chip_topology",
    "chip_topology_dict",
    "colocated_deployment",
    "compute_dtypes",
    "declares_kv_cache",
    "dominates",
    "full_cross_product",
    "graph",
    "iter_ops",
    "oracle",
    "ops_by_id",
    "prefill_only_groups",
    "resource_ratio_bounds",
    "resource_ratios",
    "role_for",
    "scale_link_bandwidth",
    "scale_oversubscription",
    "simulate_cell",
    "strategy_deployment",
    "total",
]
