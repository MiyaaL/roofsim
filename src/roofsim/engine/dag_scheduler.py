"""L1 multi-resource DAG critical-path scheduler (Milestone M1-04).

Pure standard library.  Pipeline: ``lower -> cost -> schedule``.

Scheduling model
----------------
* Task = lowered node active in the phase (:meth:`SimGraph.nodes_for_phase`),
  duration = :attr:`OpCostResult.t_layer_ms` (one physical layer).
* Resource = ``execution["stream_id"]``.  Default ``"main"``, except
  ``kv_transfer`` nodes annotated ``layerwise_async`` (stream ``"kv_transfer"``)
  and ``memory_prefetch`` nodes (stream ``"prefetch"``), which run on their own
  stream and only gate their consumers.  A resource runs one task at a time.
* ``tensor`` and ``control`` edges are both precedence constraints.
* Deterministic list scheduling in ``topological_order()``:
  ``start = max(max pred finish, resource free time)``; step time = makespan.
* A ``kv_transfer`` is billed to its sending role only: it is skipped when its
  ``src_role`` differs from the simulated role, or when every predecessor is
  inactive in the phase (the P->D transfer is part of the prefill step, never
  of each decode step).

Folded evaluation
-----------------
The reference semantics is list scheduling of ``expand_layer_groups()``.  The
folded evaluator works on a *reduced* expansion where each group keeps
``min(repeat, 3)`` copies (first, middle, last); the middle copy stands in for
``repeat - 2`` identical copies by scaling its durations by ``repeat - 2``.
Copies of a group are separated by a full barrier (every sink of copy ``i``
feeds every source of copy ``i + 1``), so the reduced graph preserves
reachability exactly.  Two cases are provably exact:

1. ``folded_critical_path`` — on every resource the tasks are totally ordered
   by precedence.  Then list scheduling degenerates to the DAG critical path,
   which the reduced graph reproduces exactly (start times included).
2. ``folded_serial`` — every task uses one resource.  The makespan is then the
   sum of all durations regardless of order.

Anything else (e.g. independent branches contending for a shared stream while
another stream is active) falls back automatically to ``expanded`` scheduling.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from roofsim.cost.roofline import (
    BOUND_TYPES,
    CostModelConfig,
    OpCostResult,
    RooflineCostModel,
    node_activation_bytes,
    node_kv_cache_bytes,
    node_weight_bytes,
)
from roofsim.hardware.topology import ClusterTopology, RankPlacement
from roofsim.ir.simgraph import (
    LayerGroup,
    OpType,
    SimEdge,
    SimGraph,
    SimNode,
    UnboundSymbolError,
    evaluate_shape_expr,
)
from roofsim.passes.pipeline import lower_graph

DEFAULT_STREAM = "main"
EVALUATION_MODES = ("auto", "expanded")


@dataclass
class StepSimulationResult:
    scenario_name: str
    phase: str
    total_step_ms: float
    compute_bound_ms: float
    hbm_bound_ms: float
    comm_bound_ms: float
    launch_bound_ms: float
    dominant_bottleneck: str
    hbm_peak_gb: float
    hbm_capacity_gb: float
    oom: bool
    op_results: list[OpCostResult] = field(default_factory=list)
    trace_events: list[dict[str, Any]] = field(default_factory=list)
    role: str | None = None
    chip_name: str | None = None
    #: ``folded_critical_path`` | ``folded_serial`` | ``expanded``
    evaluation: str = ""
    hbm_breakdown_gb: dict[str, float] = field(default_factory=dict)
    bindings: dict[str, int] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Streams & phase sub-graph                                                   #
# --------------------------------------------------------------------------- #
def stream_of(node: SimNode) -> str:
    """Resource (stream) a node runs on (see module docstring)."""
    stream = node.execution.get("stream_id") if isinstance(node.execution, Mapping) else None
    if stream:
        return str(stream)
    if node.op_type is OpType.KV_TRANSFER and node.attributes.get("layerwise_async"):
        return "kv_transfer"
    if node.op_type is OpType.MEMORY_PREFETCH:
        return "prefetch"
    return DEFAULT_STREAM


def phase_subgraph(graph: SimGraph, phase: str, role: str | None = None) -> SimGraph:
    """Sub-graph of tasks scheduled in ``phase`` on ``role`` (nodes shared, not copied).

    A ``kv_transfer`` is dropped when it is annotated with a ``src_role`` other
    than ``role`` (the P->D hand-off is billed to the sending role only) or when
    none of its predecessors is active in ``phase``.
    """
    active = {n.node_id for n in graph.nodes_for_phase(phase)}
    preds: dict[str, set[str]] = {}
    for e in graph.edges:
        preds.setdefault(e.dst, set()).add(e.src)
    keep: list[SimNode] = []
    for node in graph.nodes:
        if node.node_id not in active:
            continue
        p = preds.get(node.node_id, set())
        if node.op_type is OpType.KV_TRANSFER:
            src_role = node.attributes.get("src_role")
            if role is not None and src_role and src_role != role:
                continue  # hand-off billed to the sending role
            if p and not (p & active):
                continue  # hand-off owned by the producing phase
        keep.append(node)
    ids = {n.node_id for n in keep}
    used_groups = {n.layer_group_id for n in keep if n.layer_group_id}
    return SimGraph(
        graph_id=graph.graph_id,
        source_frontend=graph.source_frontend,
        schema_version=graph.schema_version,
        model_name=graph.model_name,
        symbolic_dims=dict(graph.symbolic_dims),
        layer_groups=[g for g in graph.layer_groups if g.group_id in used_groups],
        nodes=keep,
        edges=[e for e in graph.edges if e.src in ids and e.dst in ids],
    )


# --------------------------------------------------------------------------- #
# Generic list scheduler                                                      #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _Task:
    task_id: str
    base_id: str
    layer: int | None
    stream: str
    duration: float  # ms


def _schedule(
    graph: SimGraph, tasks: Mapping[str, _Task], *, use_resources: bool = True
) -> dict[str, tuple[float, float]]:
    """List-schedule ``graph`` in ``topological_order()``; ``{task: (start, finish)}`` ms."""
    preds: dict[str, list[str]] = {}
    for e in graph.edges:
        preds.setdefault(e.dst, []).append(e.src)
    free: dict[str, float] = {}
    times: dict[str, tuple[float, float]] = {}
    for node in graph.topological_order():
        task = tasks[node.node_id]
        start = max((times[p][1] for p in preds.get(node.node_id, ())), default=0.0)
        if use_resources:
            start = max(start, free.get(task.stream, 0.0))
        finish = start + task.duration
        times[node.node_id] = (start, finish)
        if use_resources:
            free[task.stream] = finish
    return times


def _clone_map(graph: SimGraph) -> dict[str, tuple[str, int | None]]:
    """``expanded node id -> (template id, layer index)`` per ``expand_layer_groups``."""
    groups = graph.get_layer_group_map()
    out: dict[str, tuple[str, int | None]] = {}
    for node in graph.nodes:
        if node.layer_group_id is None:
            out[node.node_id] = (node.node_id, None)
        else:
            for i in range(groups[node.layer_group_id].repeat):
                out[SimGraph._expanded_node_id(node.node_id, i)] = (node.node_id, i)
    return out


def _reduced(graph: SimGraph) -> tuple[SimGraph, dict[str, int]]:
    """Graph whose groups keep ``min(repeat, 3)`` copies; returns original repeats."""
    repeats = {g.group_id: g.repeat for g in graph.layer_groups}
    reduced = SimGraph(
        graph_id=graph.graph_id,
        symbolic_dims=dict(graph.symbolic_dims),
        layer_groups=[
            LayerGroup(
                group_id=g.group_id,
                repeat=min(g.repeat, 3),
                stage=g.stage,
                active_in_phases=list(g.active_in_phases),
            )
            for g in graph.layer_groups
        ],
        nodes=[
            SimNode(
                node_id=n.node_id,
                op_type=n.op_type,
                layer_group_id=n.layer_group_id,
                execution={"stream_id": stream_of(n)},
            )
            for n in graph.nodes
        ],
        edges=[SimEdge(e.src, e.dst, e.edge_kind) for e in graph.edges],
    )
    return reduced.expand_layer_groups(), repeats


def _streams_totally_ordered(graph: SimGraph, streams: Mapping[str, str]) -> bool:
    order = graph.topological_order()
    index = {n.node_id: i for i, n in enumerate(order)}
    succs: dict[str, list[str]] = {}
    for e in graph.edges:
        succs.setdefault(e.src, []).append(e.dst)
    reach: dict[str, int] = {}
    for node in reversed(order):
        bits = 1 << index[node.node_id]
        for s in succs.get(node.node_id, ()):
            bits |= reach[s]
        reach[node.node_id] = bits
    last: dict[str, str] = {}
    for node in order:
        stream = streams[node.node_id]
        prev = last.get(stream)
        if prev is not None and not (reach[prev] >> index[node.node_id]) & 1:
            return False
        last[stream] = node.node_id
    return True


# --------------------------------------------------------------------------- #
# Evaluations                                                                 #
# --------------------------------------------------------------------------- #
_Placed = list[tuple[_Task, float]]  # (task, start ms)


def _evaluate_expanded(phase_graph: SimGraph, durations: Mapping[str, float]) -> tuple[float, _Placed]:
    expanded = phase_graph.expand_layer_groups()
    by_id = {n.node_id: n for n in phase_graph.nodes}
    tasks = {
        tid: _Task(tid, base, layer, stream_of(by_id[base]), durations[base])
        for tid, (base, layer) in _clone_map(phase_graph).items()
    }
    times = _schedule(expanded, tasks)
    placed = [(tasks[n.node_id], times[n.node_id][0]) for n in expanded.topological_order()]
    return max((f for _, f in times.values()), default=0.0), placed


def _evaluate_folded(
    phase_graph: SimGraph, durations: Mapping[str, float]
) -> tuple[float, _Placed, str] | None:
    reduced, repeats = _reduced(phase_graph)
    by_id = {n.node_id: n for n in phase_graph.nodes}
    clone = _clone_map(
        SimGraph(
            graph_id="__reduced__",
            layer_groups=[
                LayerGroup(group_id=g, repeat=min(r, 3)) for g, r in repeats.items()
            ],
            nodes=phase_graph.nodes,
        )
    )
    streams = {tid: stream_of(by_id[base]) for tid, (base, _) in clone.items()}

    def scale(base: str, k: int | None) -> int:
        gid = by_id[base].layer_group_id
        if gid is None or k != 1 or repeats[gid] < 3:
            return 1
        return repeats[gid] - 2

    tasks = {
        tid: _Task(tid, base, k, streams[tid], durations[base] * scale(base, k))
        for tid, (base, k) in clone.items()
    }

    if _streams_totally_ordered(reduced, streams):
        mode = "folded_critical_path"
        times = _schedule(reduced, tasks, use_resources=False)
    elif len(set(streams.values())) <= 1:
        mode = "folded_serial"
        times = {}
        t = 0.0
        for node in reduced.topological_order():
            times[node.node_id] = (t, t + tasks[node.node_id].duration)
            t += tasks[node.node_id].duration
    else:
        return None
    makespan = max((f for _, f in times.values()), default=0.0)
    return makespan, _unroll(reduced, tasks, times, repeats, by_id, mode), mode


def _unroll(
    reduced: SimGraph,
    tasks: Mapping[str, _Task],
    times: Mapping[str, tuple[float, float]],
    repeats: Mapping[str, int],
    by_id: Mapping[str, SimNode],
    mode: str,
) -> _Placed:
    """Per-physical-layer placements from the reduced schedule (middle copy unrolled)."""
    placed: _Placed = []
    # Middle-copy geometry per group: barrier start t1 and per-copy span L.
    mid_start: dict[str, float] = {}
    mid_span: dict[str, float] = {}
    for tid, task in tasks.items():
        gid = by_id[task.base_id].layer_group_id
        if gid is None or task.layer != 1 or repeats[gid] < 3:
            continue
        s, f = times[tid]
        mid_start[gid] = min(mid_start.get(gid, s), s)
        mid_span[gid] = max(mid_span.get(gid, f), f)
    for gid in mid_start:
        mid_span[gid] = (mid_span[gid] - mid_start[gid]) / (repeats[gid] - 2)

    emitted_mid: set[str] = set()
    for node in reduced.topological_order():
        task = tasks[node.node_id]
        gid = by_id[task.base_id].layer_group_id
        r = repeats.get(gid, 1) if gid else 1
        s, _ = times[node.node_id]
        if gid is None or r < 3:
            placed.append((task, s))
            continue
        if task.layer == 0:
            placed.append((task, s))
        elif task.layer == 2:
            placed.append((_Task(task.task_id, task.base_id, r - 1, task.stream, task.duration), s))
        elif mode == "folded_critical_path":
            base_dur = task.duration / (r - 2)
            rel = (s - mid_start[gid]) / (r - 2)
            for k in range(1, r - 1):
                t = mid_start[gid] + (k - 1) * mid_span[gid] + rel
                placed.append((_Task(task.task_id, task.base_id, k, task.stream, base_dur), t))
        elif gid not in emitted_mid:
            # Serial: emit all middle copies contiguously (any topo-consistent
            # order on a single stream has the same makespan).
            emitted_mid.add(gid)
            members = [
                tasks[n.node_id]
                for n in reduced.topological_order()
                if tasks[n.node_id].layer == 1 and by_id[tasks[n.node_id].base_id].layer_group_id == gid
            ]
            t = s
            for k in range(1, r - 1):
                for m in members:
                    d = m.duration / (r - 2)
                    placed.append((_Task(m.task_id, m.base_id, k, m.stream, d), t))
                    t += d
    if mode == "folded_serial":
        # Re-time sequentially so that the unrolled trace is gap-free.
        t = 0.0
        retimed: _Placed = []
        for task, _ in placed:
            retimed.append((task, t))
            t += task.duration
        placed = retimed
    return placed


# --------------------------------------------------------------------------- #
# Deployment helpers                                                          #
# --------------------------------------------------------------------------- #
def resolve_role_placements(
    topology: ClusterTopology, deployment: Mapping[str, Any]
) -> dict[str, list[RankPlacement]]:
    roles = deployment.get("roles") or {}
    out: dict[str, list[RankPlacement]] = {}
    for name, cfg in roles.items():
        bindings = cfg.get("node_bindings") or []
        out[str(name)] = topology.resolve_rank_bindings(list(bindings)) if bindings else []
    return out


def role_chip(placements: list[RankPlacement], role: str) -> str:
    chips = {p.chip_name for p in placements}
    if not chips:
        raise ValueError(f"Role {role!r} has no rank placements")
    if len(chips) > 1:
        raise ValueError(f"Role {role!r} spans heterogeneous chips {sorted(chips)}")
    return chips.pop()


def _resident_phases(deployment: Mapping[str, Any], role: str, phase: str) -> tuple[str, ...]:
    """Phases whose weights are resident on ``role``'s ranks.

    In P-D disaggregation a ``prefill`` / ``decode`` role only hosts the layers
    of its own phase; otherwise (colocated) both phases' weights are resident.
    """
    if deployment.get("mode") == "pd_disaggregated" and role in ("prefill", "decode"):
        return (role,)
    return ("prefill", "decode")


def _int_bindings(graph: SimGraph, bindings: Mapping[str, int] | None) -> dict[str, int]:
    out = {
        k: v
        for k, v in graph.symbolic_dims.items()
        if isinstance(v, int) and not isinstance(v, bool)
    }
    out.update(dict(bindings or {}))
    return out


def hbm_footprint(
    lowered: SimGraph,
    phase_graph: SimGraph,
    deployment: Mapping[str, Any],
    role: str,
    phase: str,
    bindings: Mapping[str, int],
) -> dict[str, float]:
    """Per-rank HBM footprint in bytes: ``{"weights", "kv_cache", "activations", "peak"}``.

    * weights = Σ over resident nodes of ``weight_bytes * repeat / per_rank.weights``
      (resident = nodes of :func:`_resident_phases`, members of fused nodes included);
    * kv_cache = ``bytes_per_token_override * context_len * batch`` when the
      override is set (``context_len = S_ctx``, the full cached context, ``batch = B``, from
      ``bindings``), else Σ over attention nodes of the phase of their declared KV
      tensors (:func:`roofsim.cost.roofline.kv_cache_inputs`) ``* repeat``;
    * activations = max over phase nodes of boundary input + output bytes.
    """
    resident_ids: set[str] = set()
    for ph in _resident_phases(deployment, role, phase):
        resident_ids |= {n.node_id for n in lowered.nodes_for_phase(ph)}
    weights = sum(
        node_weight_bytes(n, bindings) * lowered.effective_repeat(n)
        for n in lowered.nodes
        if n.node_id in resident_ids
    )
    override = ((deployment.get("kv_cache") or {}).get("bytes_per_token_override"))
    if override is not None:
        ctx = int(bindings.get("S_ctx", 0))
        kv = float(override) * ctx * int(bindings.get("B", 1))
    else:
        kv = sum(
            node_kv_cache_bytes(n, bindings) * phase_graph.effective_repeat(n)
            for n in phase_graph.nodes
        )
    acts = max((node_activation_bytes(n, bindings) for n in phase_graph.nodes), default=0.0)
    return {"weights": weights, "kv_cache": kv, "activations": acts, "peak": weights + kv + acts}


# --------------------------------------------------------------------------- #
# Public entry points                                                         #
# --------------------------------------------------------------------------- #
def simulate_step(
    graph: SimGraph,
    topology: ClusterTopology,
    deployment: Mapping[str, Any],
    role: str,
    phase: str,
    bindings: Mapping[str, int] | None = None,
    config: CostModelConfig | None = None,
    *,
    scenario_name: str = "",
    lowered: bool = False,
    graph_patch: Mapping[str, Any] | None = None,
    evaluation: str = "auto",
) -> StepSimulationResult:
    """Lower ``graph`` for ``role``, cost every phase task and schedule the step.

    ``lowered=True`` skips the pass pipeline (``graph`` is already lowered or
    is deliberately costed un-lowered; missing sharding => divisors of 1).
    ``evaluation="expanded"`` forces the reference expanded scheduler.
    """
    if evaluation not in EVALUATION_MODES:
        raise ValueError(f"evaluation must be one of {EVALUATION_MODES}, got {evaluation!r}")
    config = config or CostModelConfig.from_deployment(deployment)
    if lowered:
        low = graph.specialize(dict(bindings)) if bindings else graph
    else:
        low = lower_graph(
            graph, deployment, role, bindings=bindings, topology=topology, graph_patch=graph_patch
        )
    effective = _int_bindings(low, bindings)
    placements = resolve_role_placements(topology, deployment)
    if role not in placements:
        raise ValueError(f"Role {role!r} not found in deployment roles {sorted(placements)}")
    chip = role_chip(placements[role], role)
    pd = (deployment.get("kv_cache") or {}).get("pd_transfer") or {}
    model = RooflineCostModel(
        topology,
        chip,
        config,
        bindings=effective,
        role_placements=placements,
        role=role,
        graph=low,
        default_kv_fabric=str(pd.get("fabric", "auto")),
    )

    pg = phase_subgraph(low, phase, role)
    results: list[OpCostResult] = [model.cost_node(n, pg.effective_repeat(n)) for n in pg.nodes]
    by_id = {r.node_id: r for r in results}
    durations = {nid: r.t_layer_ms for nid, r in by_id.items()}

    folded = _evaluate_folded(pg, durations) if evaluation == "auto" else None
    if folded is not None:
        makespan, placed, mode = folded
    else:
        makespan, placed = _evaluate_expanded(pg, durations)
        mode = "expanded"

    totals = dict.fromkeys(BOUND_TYPES, 0.0)
    for r in results:
        totals[r.bound_type] += r.t_total_ms
    dominant = BOUND_TYPES[0]
    for b in BOUND_TYPES[1:]:
        if totals[b] > totals[dominant]:
            dominant = b

    try:
        footprint = hbm_footprint(low, pg, deployment, role, phase, effective)
    except UnboundSymbolError as exc:
        raise ValueError(f"Cannot size HBM footprint: {exc}") from exc
    capacity = model.hbm_capacity_bytes

    nodes = {n.node_id: n for n in pg.nodes}
    events = [_trace_event(task, start, by_id[task.base_id], nodes[task.base_id], role) for task, start in placed]

    return StepSimulationResult(
        scenario_name=scenario_name or f"{graph.graph_id}:{role}:{phase}",
        phase=phase,
        total_step_ms=makespan,
        compute_bound_ms=totals["compute"],
        hbm_bound_ms=totals["hbm"],
        comm_bound_ms=totals["comm"],
        launch_bound_ms=totals["launch"],
        dominant_bottleneck=dominant,
        hbm_peak_gb=footprint["peak"] / 1e9,
        hbm_capacity_gb=capacity / 1e9,
        oom=footprint["peak"] > capacity,
        op_results=results,
        trace_events=events,
        role=role,
        chip_name=chip,
        evaluation=mode,
        hbm_breakdown_gb={k: v / 1e9 for k, v in footprint.items()},
        bindings=effective,
    )


def _trace_event(
    task: _Task, start_ms: float, res: OpCostResult, node: SimNode, role: str
) -> dict[str, Any]:
    name = node.name or node.node_id
    if task.layer is not None:
        name = f"{name}[L{task.layer}]"
    return {
        "name": name,
        "cat": res.bound_type,
        "ph": "X",
        "ts": start_ms * 1e3,
        "dur": task.duration * 1e3,
        "pid": role,
        "tid": task.stream,
        "args": {
            "node_id": node.node_id,
            "op_type": res.op_type,
            "layer": task.layer,
            "bound_type": res.bound_type,
            "t_compute_ms": res.t_compute_ms,
            "t_hbm_ms": res.t_hbm_ms,
            "t_comm_ms": res.t_comm_ms,
            "t_launch_ms": res.t_launch_ms,
        },
    }


class L1StepCostOracle:
    """:class:`~roofsim.engine.des_interface.StepCostOracle` backed by :func:`simulate_step`.

    ``estimate_step`` binds ``B = batch_size``, ``S_new = active_tokens`` (new
    tokens per sequence) and ``S_ctx = context_tokens``.  Every other symbol of
    ``graph.symbolic_dims`` is bound from ``extra_bindings`` (int or expression
    over the bound names, e.g. ``{"M": "B * S_new"}``) or, when its declared
    value is an expression over already-bound names, by evaluating it;
    :attr:`DEFAULT_DERIVED` supplies ``M = B * S_new`` when ``M`` is declared
    free.  The
    ``"mixed"`` phase is costed with the prefill-phase graph.
    """

    #: Derived symbols bound when declared but left free in ``symbolic_dims``
    #: (``M`` = tokens processed in the step = ``B * S_new``).
    DEFAULT_DERIVED: dict[str, str] = {"M": "B * S_new"}

    def __init__(
        self,
        graph: SimGraph,
        topology: ClusterTopology,
        deployment: Mapping[str, Any],
        config: CostModelConfig | None = None,
        *,
        extra_bindings: Mapping[str, int | str] | None = None,
    ) -> None:
        self.graph = graph
        self.topology = topology
        self.deployment = deployment
        self.config = config
        self.extra_bindings = dict(extra_bindings or {})

    def bindings_for(self, state: Any) -> dict[str, int]:
        b: dict[str, int] = {
            "B": int(state.batch_size),
            "S_new": int(state.active_tokens),
            "S_ctx": int(state.context_tokens),
        }
        pending: dict[str, int | str] = {}
        for k, v in self.graph.symbolic_dims.items():
            if not k.isidentifier() or k in b:
                continue
            if isinstance(v, int) and not isinstance(v, bool):
                b[k] = v
            elif isinstance(v, str) and v != k:
                pending[k] = v
        for k, v in self.DEFAULT_DERIVED.items():
            if k in self.graph.symbolic_dims and k not in b and k not in pending:
                pending[k] = v
        pending.update(self.extra_bindings)
        for _ in range(len(pending) + 1):
            progressed = False
            for k, v in list(pending.items()):
                try:
                    b[k] = v if isinstance(v, int) else evaluate_shape_expr(v, b)
                except UnboundSymbolError:
                    continue
                del pending[k]
                progressed = True
            if not progressed:
                break
        if pending:
            raise ValueError(f"Cannot bind symbols {sorted(pending)} from the batch state")
        return b

    def estimate_step(self, role: str, state: Any) -> StepSimulationResult:
        phase = "prefill" if state.phase == "mixed" else state.phase
        return simulate_step(
            self.graph,
            self.topology,
            self.deployment,
            role,
            phase,
            self.bindings_for(state),
            self.config,
            scenario_name=f"{role}:{state.phase}:B{state.batch_size}",
        )


__all__ = [
    "DEFAULT_STREAM",
    "L1StepCostOracle",
    "StepSimulationResult",
    "hbm_footprint",
    "phase_subgraph",
    "resolve_role_placements",
    "simulate_step",
    "stream_of",
]
