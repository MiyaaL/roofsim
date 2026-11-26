"""Scenario simulation & cartesian parameter sweeps over :func:`simulate_step` (M1-05).

Pure standard library.  This module never re-derives a cost: every number of a
point comes from :func:`roofsim.engine.dag_scheduler.simulate_step`; this module
only maps a workload *scenario* onto symbol bindings, applies sweep overrides,
and derives throughput / SLO / economics metrics from the step result.

Scenario -> bindings
--------------------
* ``B = batch_size_per_gpu`` (default 1), ``S_ctx = context_len``,
  ``S_new = new_input_len`` (default ``1`` for decode, ``context_len`` for prefill).
* Integer values declared in ``graph.symbolic_dims`` are implicit bindings.
* Explicit overrides (``--bind`` / sweep symbol params) win over both.
* Free symbols declared as expressions over bound names are evaluated; free
  symbols listed in :attr:`L1StepCostOracle.DEFAULT_DERIVED` (``M = B * S_new``)
  are derived when declared/referenced but left unbound.
* Any symbol referenced by a tensor shape that is still unbound raises
  :class:`UnboundSymbolsError` (a :class:`UsageError`).

Derived metrics (per record, ``step_s = step_ms / 1e3``)
-------------------------------------------------------
* ``step_ms = StepSimulationResult.total_step_ms``.
* prefill: ``tokens_per_s = B * S_new / step_s`` (per GPU, as ``B`` is per GPU),
  ``ttft_ms = step_ms`` (single-step time-to-first-token).
* decode: ``tpot_ms = step_ms``, ``tokens_per_s = tokens_per_s_per_gpu = B / step_s``.
* ``tokens_per_s_per_gpu = tokens_per_s`` and
  ``role_tokens_per_s = tokens_per_s_per_gpu * n_gpus`` (``n_gpus`` = role ranks).
* SLO (only when the scenario has ``slo``): ``tpot_p50_ms`` is checked against
  ``tpot_ms`` (decode); ``ttft_avg_s`` / ``ttft_p90_s`` against ``ttft_ms / 1e3``
  (prefill).  ``slo_pass`` is ``None`` when no SLO key applies to the phase.
* ``role_hourly_cost_cny = ClusterTopology.role_hourly_cost_cny(role placements)``;
  ``cny_per_m_tokens = role_hourly_cost_cny / (role_tokens_per_s * 3600 *
  utilization) * 1e6`` with ``utilization = workload.pricing.utilization``
  (default 1.0).  ``None`` when the throughput is zero.

Sweep semantics
---------------
``--param KEY=v1,v2,...`` keys are classified as

* scenario fields: ``batch_size_per_gpu``, ``context_len``, ``new_input_len``;
* deployment role fields: ``roles.<role>.<field>`` (e.g. ``roles.decode.tp``);
* deployment fusion fields: ``fusions.<field>`` (e.g. ``fusions.preset``);
* anything else must be a symbol referenced by the graph (symbol binding).

Points are the cartesian product in the order the params are given
(:func:`itertools.product`, last param fastest), nested inside the scenario
order.  A point that fails (rank mismatch, unknown preset, unbound symbol, ...)
becomes a record with ``status="error"`` and the message instead of aborting.
"""

from __future__ import annotations

import ast
import copy
import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from roofsim.cost.roofline import CostModelConfig
from roofsim.engine.dag_scheduler import (
    L1StepCostOracle,
    StepSimulationResult,
    resolve_role_placements,
    simulate_step,
)
from roofsim.hardware.topology import ClusterTopology
from roofsim.ir.simgraph import SimGraph, SymbolicEvalError, UnboundSymbolError, evaluate_shape_expr

SCENARIO_FIELDS = ("batch_size_per_gpu", "context_len", "new_input_len")
STATUS_OK = "ok"
STATUS_ERROR = "error"


class UsageError(ValueError):
    """Invalid user input (unknown scenario/role, bad ``--param``/``--bind``, ...)."""


class UnboundSymbolsError(UsageError):
    def __init__(self, symbols: Sequence[str]) -> None:
        self.symbols = sorted(set(symbols))
        super().__init__(
            "Unbound symbolic dimensions: "
            + ", ".join(self.symbols)
            + " (bind them with --bind SYM=INT)"
        )


@dataclass
class SimulationRecord:
    """One simulated (scenario, role[, sweep point]) and its derived metrics."""

    scenario: str
    role: str
    phase: str
    status: str = STATUS_OK
    error: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    point_index: int | None = None
    mode: str = "roofline_ideal"
    metrics: dict[str, Any] = field(default_factory=dict)
    #: Roofline ceilings of the role chip: ``{"chip", "hbm_bandwidth_tbps", "compute_pflops"}``.
    hardware: dict[str, Any] = field(default_factory=dict)
    result: StepSimulationResult | None = None

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK


# --------------------------------------------------------------------------- #
# Symbols & bindings                                                          #
# --------------------------------------------------------------------------- #
def _expr_names(expr: str) -> set[str]:
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError:
        return set()
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


def referenced_symbols(graph: SimGraph) -> set[str]:
    """Identifiers referenced by any tensor shape of ``graph``."""
    names: set[str] = set()
    for node in graph.nodes:
        for tensor in (*node.inputs, *node.weights, *node.outputs):
            for dim in tensor.shape:
                if isinstance(dim, str):
                    names |= _expr_names(dim)
    return names


def graph_symbols(graph: SimGraph) -> set[str]:
    """Referenced symbols plus every identifier declared in ``symbolic_dims``."""
    return referenced_symbols(graph) | {k for k in graph.symbolic_dims if k.isidentifier()}


def scenario_bindings(scenario: Mapping[str, Any]) -> dict[str, int]:
    """``B`` / ``S_new`` / ``S_ctx`` from a workload scenario (see module docstring)."""
    phase = scenario.get("phase")
    ctx = scenario.get("context_len")
    if ctx is None:
        raise UsageError(f"Scenario {scenario.get('name')!r} has no context_len")
    s_new = scenario.get("new_input_len")
    if s_new is None:
        s_new = 1 if phase == "decode" else ctx
    return {
        "B": int(scenario.get("batch_size_per_gpu", 1)),
        "S_new": int(s_new),
        "S_ctx": int(ctx),
    }


def resolve_bindings(
    graph: SimGraph,
    base: Mapping[str, int],
    overrides: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Concrete bindings for ``graph`` (see module docstring); raises :class:`UnboundSymbolsError`."""
    b: dict[str, int] = {
        k: v
        for k, v in graph.symbolic_dims.items()
        if isinstance(v, int) and not isinstance(v, bool)
    }
    b.update({k: int(v) for k, v in base.items()})
    b.update({k: int(v) for k, v in (overrides or {}).items()})
    referenced = referenced_symbols(graph)
    pending: dict[str, str] = {}
    for k, v in graph.symbolic_dims.items():
        if k.isidentifier() and k not in b and isinstance(v, str) and v != k:
            pending[k] = v
    for k, v in L1StepCostOracle.DEFAULT_DERIVED.items():
        if k not in b and k not in pending and (k in graph.symbolic_dims or k in referenced):
            pending[k] = v
    progressed = True
    while pending and progressed:
        progressed = False
        for k, v in list(pending.items()):
            try:
                b[k] = evaluate_shape_expr(v, b)
            except UnboundSymbolError:
                continue
            except SymbolicEvalError as exc:
                raise UsageError(f"Cannot evaluate symbol {k} = {v!r}: {exc}") from exc
            del pending[k]
            progressed = True
    missing = (referenced | set(pending)) - set(b)
    if missing:
        raise UnboundSymbolsError(sorted(missing))
    return b


# --------------------------------------------------------------------------- #
# Selection helpers                                                           #
# --------------------------------------------------------------------------- #
def select_scenarios(workload: Mapping[str, Any], name: str | None = None) -> list[dict[str, Any]]:
    scenarios = list(workload.get("scenarios") or [])
    if name is None:
        return scenarios
    picked = [s for s in scenarios if s.get("name") == name]
    if not picked:
        known = ", ".join(str(s.get("name")) for s in scenarios)
        raise UsageError(f"Unknown scenario {name!r}; known scenarios: {known}")
    return picked


def select_role(deployment: Mapping[str, Any], phase: str, role: str | None = None) -> str:
    """``role`` if given, else the role named like ``phase``, else the only role."""
    roles = list((deployment.get("roles") or {}).keys())
    if role is not None:
        if role not in roles:
            raise UsageError(f"Unknown role {role!r}; deployment roles: {', '.join(roles)}")
        return role
    if phase in roles:
        return phase
    if len(roles) == 1:
        return roles[0]
    raise UsageError(
        f"Cannot infer the role for phase {phase!r} among roles {roles}; pass --role"
    )


def chip_ceilings(topology: ClusterTopology, chip: str) -> dict[str, Any]:
    """Roofline ceilings of ``chip``: effective peak PFLOPS per dtype and HBM bandwidth."""
    profile = topology.chip_profiles.get(chip) or {}
    peaks: dict[str, float] = {}
    for dtype in sorted(profile.get("compute_pflops") or {}):
        try:
            peaks[dtype] = float(topology.resolve_precision(chip, dtype).compute_pflops)
        except (ValueError, KeyError):
            continue
    hbm = profile.get("hbm") or {}
    return {
        "chip": chip,
        "hbm_bandwidth_tbps": float(hbm.get("bandwidth_tbps", 0.0) or 0.0),
        "compute_pflops": peaks,
    }


# --------------------------------------------------------------------------- #
# Metrics                                                                     #
# --------------------------------------------------------------------------- #
def derive_metrics(
    result: StepSimulationResult,
    scenario: Mapping[str, Any],
    topology: ClusterTopology,
    deployment: Mapping[str, Any],
    pricing: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Throughput / SLO / economics metrics (formulas in the module docstring)."""
    step_ms = result.total_step_ms
    step_s = step_ms / 1e3
    b = result.bindings
    batch = int(b.get("B", 1))
    s_new = int(b.get("S_new", 1))
    m: dict[str, Any] = {
        "step_ms": step_ms,
        "dominant_bottleneck": result.dominant_bottleneck,
        "hbm_peak_gb": result.hbm_peak_gb,
        "hbm_capacity_gb": result.hbm_capacity_gb,
        "oom": result.oom,
        "B": batch,
        "S_new": s_new,
        "S_ctx": int(b.get("S_ctx", 0)),
        "ttft_ms": None,
        "tpot_ms": None,
    }
    if result.phase == "prefill":
        tokens = batch * s_new / step_s if step_s > 0 else 0.0
        m["ttft_ms"] = step_ms
    else:
        tokens = batch / step_s if step_s > 0 else 0.0
        m["tpot_ms"] = step_ms
    m["tokens_per_s"] = tokens
    m["tokens_per_s_per_gpu"] = tokens

    placements = resolve_role_placements(topology, deployment).get(result.role or "", [])
    n_gpus = len(placements)
    hourly = topology.role_hourly_cost_cny(placements) if placements else 0.0
    util = float((pricing or {}).get("utilization", 1.0) or 1.0)
    role_tokens = tokens * n_gpus
    m["n_gpus"] = n_gpus
    m["role_tokens_per_s"] = role_tokens
    m["role_hourly_cost_cny"] = hourly
    m["utilization"] = util
    m["cny_per_m_tokens"] = (
        hourly / (role_tokens * 3600.0 * util) * 1e6 if role_tokens > 0 else None
    )

    slo = scenario.get("slo") or {}
    checks: dict[str, bool] = {}
    if result.phase == "decode" and "tpot_p50_ms" in slo:
        checks["tpot_p50_ms"] = step_ms <= float(slo["tpot_p50_ms"])
    if result.phase == "prefill":
        for key in ("ttft_avg_s", "ttft_p90_s"):
            if key in slo:
                checks[key] = step_s <= float(slo[key])
    m["slo_checks"] = checks
    m["slo_pass"] = all(checks.values()) if checks else None
    return m


# --------------------------------------------------------------------------- #
# Running points                                                              #
# --------------------------------------------------------------------------- #
def cost_config(deployment: Mapping[str, Any], mode: str | None = None) -> CostModelConfig:
    """``CostModelConfig`` from ``deployment.fusions.enable_*`` plus ``mode``."""
    overrides = {"mode": mode} if mode else {}
    return CostModelConfig.from_deployment(deployment, **overrides)


def simulate_scenario(
    graph: SimGraph,
    topology: ClusterTopology,
    deployment: Mapping[str, Any],
    scenario: Mapping[str, Any],
    *,
    role: str | None = None,
    mode: str | None = None,
    binds: Mapping[str, int] | None = None,
    pricing: Mapping[str, Any] | None = None,
    graph_patch: Mapping[str, Any] | None = None,
) -> SimulationRecord:
    """Simulate one scenario on one role.  Raises on any error (CLI ``simulate``).

    ``graph_patch`` is an inline ``graph_patch.json`` document forwarded to
    :func:`simulate_step` (``None`` keeps ``fusions.graph_patch_path`` semantics).
    """
    phase = str(scenario.get("phase"))
    role_name = select_role(deployment, phase, role)
    bindings = resolve_bindings(graph, scenario_bindings(scenario), binds)
    config = cost_config(deployment, mode)
    result = simulate_step(
        graph,
        topology,
        deployment,
        role_name,
        phase,
        bindings,
        config,
        scenario_name=str(scenario.get("name", "")),
        graph_patch=graph_patch,
    )
    return SimulationRecord(
        scenario=str(scenario.get("name", "")),
        role=role_name,
        phase=phase,
        mode=config.mode,
        metrics=derive_metrics(result, scenario, topology, deployment, pricing),
        hardware=chip_ceilings(topology, result.chip_name or ""),
        result=result,
    )


@dataclass(frozen=True)
class SweepParam:
    key: str
    values: tuple[Any, ...]
    kind: str  # "scenario" | "role" | "fusions" | "symbol"


def parse_param(spec: str) -> tuple[str, list[str]]:
    """``"KEY=v1,v2"`` -> ``("KEY", ["v1", "v2"])`` (raises :class:`UsageError`)."""
    if "=" not in spec:
        raise UsageError(f"Bad --param {spec!r}: expected KEY=v1,v2,...")
    key, _, raw = spec.partition("=")
    key = key.strip()
    values = [v.strip() for v in raw.split(",")]
    if not key or not values or any(v == "" for v in values):
        raise UsageError(f"Bad --param {spec!r}: expected KEY=v1,v2,... with non-empty values")
    return key, values


def _int_value(key: str, raw: str) -> int:
    try:
        return int(raw)
    except ValueError:
        raise UsageError(f"Bad --param {key}: value {raw!r} is not an integer") from None


def build_sweep_params(
    specs: Sequence[str], graph: SimGraph, deployment: Mapping[str, Any]
) -> list[SweepParam]:
    """Parse and classify ``--param`` specs (see module docstring)."""
    out: list[SweepParam] = []
    seen: set[str] = set()
    symbols = graph_symbols(graph)
    roles = deployment.get("roles") or {}
    for spec in specs:
        key, raw = parse_param(spec)
        if key in seen:
            raise UsageError(f"Duplicate --param key {key!r}")
        seen.add(key)
        if key in SCENARIO_FIELDS:
            out.append(SweepParam(key, tuple(_int_value(key, v) for v in raw), "scenario"))
        elif key.startswith("roles."):
            parts = key.split(".")
            if len(parts) != 3 or not parts[2]:
                raise UsageError(f"Bad --param {key!r}: expected roles.<role>.<field>")
            if parts[1] not in roles:
                raise UsageError(
                    f"Bad --param {key!r}: unknown role {parts[1]!r} (roles: {', '.join(roles)})"
                )
            out.append(SweepParam(key, tuple(_int_value(key, v) for v in raw), "role"))
        elif key.startswith("fusions."):
            parts = key.split(".")
            if len(parts) != 2 or not parts[1]:
                raise UsageError(f"Bad --param {key!r}: expected fusions.<field>")
            out.append(SweepParam(key, tuple(_coerce_scalar(v) for v in raw), "fusions"))
        elif key.isidentifier() and key in symbols:
            out.append(SweepParam(key, tuple(_int_value(key, v) for v in raw), "symbol"))
        else:
            raise UsageError(
                f"Bad --param {key!r}: not a scenario field ({', '.join(SCENARIO_FIELDS)}), "
                "roles.<role>.<field>, fusions.<field>, or a graph symbol"
            )
    return out


def _coerce_scalar(raw: str) -> Any:
    low = raw.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(raw)
    except ValueError:
        return raw


def apply_point(
    point: Mapping[str, Any],
    params: Sequence[SweepParam],
    scenario: Mapping[str, Any],
    deployment: Mapping[str, Any],
    binds: Mapping[str, int] | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, int]]:
    """Return ``(scenario, deployment, binds)`` copies with ``point`` applied."""
    sc = copy.deepcopy(dict(scenario))
    dep = copy.deepcopy(dict(deployment))
    bd = dict(binds or {})
    for p in params:
        value = point[p.key]
        if p.kind == "scenario":
            sc[p.key] = value
        elif p.kind == "role":
            _, role, fld = p.key.split(".")
            dep["roles"][role][fld] = value
        elif p.kind == "fusions":
            dep.setdefault("fusions", {})[p.key.split(".", 1)[1]] = value
        else:
            bd[p.key] = value
    return sc, dep, bd


def run_sweep(
    graph: SimGraph,
    topology: ClusterTopology,
    deployment: Mapping[str, Any],
    scenarios: Sequence[Mapping[str, Any]],
    params: Sequence[SweepParam],
    *,
    role: str | None = None,
    mode: str | None = None,
    binds: Mapping[str, int] | None = None,
    pricing: Mapping[str, Any] | None = None,
    graph_patch: Mapping[str, Any] | None = None,
) -> list[SimulationRecord]:
    """Cartesian sweep; failing points become ``status="error"`` records."""
    records: list[SimulationRecord] = []
    index = 0
    for scenario in scenarios:
        for combo in itertools.product(*(p.values for p in params)):
            point = {p.key: v for p, v in zip(params, combo, strict=True)}
            sc, dep, bd = apply_point(point, params, scenario, deployment, binds)
            phase = str(sc.get("phase"))
            try:
                rec = simulate_scenario(
                    graph, topology, dep, sc, role=role, mode=mode, binds=bd, pricing=pricing,
                    graph_patch=graph_patch,
                )
            except (ValueError, KeyError, ZeroDivisionError) as exc:
                try:
                    role_name = select_role(dep, phase, role)
                except UsageError:
                    role_name = role or ""
                rec = SimulationRecord(
                    scenario=str(sc.get("name", "")),
                    role=role_name,
                    phase=phase,
                    status=STATUS_ERROR,
                    error=str(exc),
                    mode=mode or "roofline_ideal",
                )
            rec.params = point
            rec.point_index = index
            records.append(rec)
            index += 1
    return records


__all__ = [
    "SCENARIO_FIELDS",
    "STATUS_ERROR",
    "STATUS_OK",
    "SimulationRecord",
    "SweepParam",
    "UnboundSymbolsError",
    "UsageError",
    "apply_point",
    "build_sweep_params",
    "chip_ceilings",
    "cost_config",
    "derive_metrics",
    "graph_symbols",
    "parse_param",
    "referenced_symbols",
    "resolve_bindings",
    "run_sweep",
    "scenario_bindings",
    "select_role",
    "select_scenarios",
    "simulate_scenario",
]
