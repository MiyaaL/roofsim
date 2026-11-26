"""Dual-mode physical Roofline cost model (Milestone M1-04).

Pure standard library.  Every lowered :class:`SimNode` is costed **per rank and
per layer**; the layer-group ``repeat`` is applied afterwards
(``t_total_ms = t_layer_ms * repeat``).

Units (decimal, matching ``cluster_hardware.schema.json``)::

    compute_pflops          1e15 FLOP/s
    hbm.bandwidth_tbps      1e12 B/s
    hbm.capacity_gb         1e9  B
    FabricRoute.effective_bw_gbps  1e9 B/s (unidirectional)
    latency_us / launch_overhead_us 1e-6 s

All reported times are milliseconds.

Four bounds per op
------------------
* ``T_compute = flops / (pflops * 1e15 * eta_c * (1 - comm_sm_fraction * [contention]))``
  with ``pflops`` from :meth:`ClusterTopology.resolve_precision` (dequantisation
  fallback included; never re-implemented here).
* ``T_hbm = (weight_bytes / per_rank.weights + (in_bytes + out_bytes) /
  per_rank.activations) / (bandwidth_tbps * 1e12 * eta_h)``; weight bytes use
  the storage dtype (:meth:`TensorMeta.nbytes`).
* ``T_comm`` — alpha/beta collective model (:func:`collective_time_s`) over the
  route obtained from ``ClusterTopology.route_collective`` / ``route_p2d``.
* ``T_launch = launch_overhead_us`` when ``enable_launch_floor``.

``op time = max(T_compute, T_hbm, T_comm, T_launch)``; ``bound_type`` is the
argmax with ties resolved in that order.

FLOPs rules (per layer, logical; divided by ``per_rank.compute``)
-----------------------------------------------------------------
``attributes["flops"]`` (number or symbolic expression) always wins.  Otherwise
the per-op-type rule from the registry (:func:`register_flops_rule`) is used:

* ``gemm`` / ``lm_head`` / ``grouped_gemm`` / ``moe_fused``:
  ``2 * rows * numel(weight)``, ``rows = numel(input0) / input0.shape[-1]``.  A
  weight-less GEMM uses its second input as the ``K x N`` operand.
* ``attention``: ``4 * q_rows * kv_per_query * d`` (``2*q*kv*d`` for ``QK^T``
  plus ``2*q*kv*d`` for ``PV``) where

  - ``q_rows = numel(input0) / input0.shape[-1]`` (query tokens in the step);
  - ``kv_per_query`` = ``attributes["kv_len"]`` if given; else the last dim of
    an integer-typed input (sparse top-k selected KV positions); else the
    sequence axis of the KV-cache input (see :func:`kv_cache_inputs`), i.e.
    ``numel / (shape[0] * shape[-1])`` of a ``[batch, seq, ..., feature]``
    tensor; else ``q_rows`` (self-attention over the step's own tokens).
    ``attributes["window_size"]`` caps it (sliding window);
  - ``d = num_q_heads * head_dim``; for low-rank (MLA-style) attention without
    ``head_dim``: ``num_q_heads * (kv_lora_rank + qk_rope_head_dim)``;
    otherwise ``output0.shape[-1]``.
* ``norm`` / ``activation`` / ``elementwise`` / ``embedding`` /
  ``sparse_indexer`` / ``moe_router`` / ``custom``: ``numel(output)``
  (memory-bound ops).
* ``collective`` / ``kv_transfer`` / ``memory_prefetch``: 0.

Fused supernodes
----------------
Every member of ``attributes["members"]`` is costed with its own (member-level)
sharding annotation; ``T_x = sum(member T_x)`` for compute/hbm/comm, ``T_launch``
is counted once, and the op time is ``max`` of the sums (overlap inside the
megakernel).  For ``fusion_kind == "prefetch"`` members contribute HBM time only.

Calibrated mode
---------------
``mode="calibrated"`` reads ``eta_c`` / ``eta_h`` from the chip's
``efficiency_model`` (see :mod:`roofsim.cost.calibration`); ``gap_breakdown``
reports ``t_calibrated - t_ideal`` per bound.  ``mode="roofline_ideal"`` forces
``eta = 1``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from roofsim.cost.calibration import COST_MODES, MODE_CALIBRATED, MODE_IDEAL, resolve_efficiency
from roofsim.hardware.topology import ClusterTopology, FabricRoute, RankPlacement
from roofsim.ir.simgraph import (
    OpType,
    SimGraph,
    SimNode,
    TensorMeta,
    evaluate_dimension,
    evaluate_shape_expr,
)

BOUND_TYPES: tuple[str, ...] = ("compute", "hbm", "comm", "launch")
COLLECTIVE_ALGORITHMS: tuple[str, ...] = ("ring", "tree", "auto")

_COMM_OPS = frozenset({"collective", "kv_transfer"})
_INT_DTYPES = frozenset({"int8", "int16", "int32", "int64", "uint8", "bool"})


# --------------------------------------------------------------------------- #
# Public result / config contracts                                            #
# --------------------------------------------------------------------------- #
@dataclass
class CostModelConfig:
    mode: str = "roofline_ideal"  # "roofline_ideal" | "calibrated"
    enable_launch_floor: bool = False
    enable_comm_sm_contention: bool = False
    #: Default all_reduce algorithm when a node has no ``collective_algorithm``.
    default_collective_algorithm: str = "auto"
    #: Named η(M, N, K) tables referenced by ``efficiency_model.calibration_profile``.
    calibration_profiles: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.mode not in COST_MODES:
            raise ValueError(f"CostModelConfig.mode must be one of {COST_MODES}, got {self.mode!r}")
        if self.default_collective_algorithm not in COLLECTIVE_ALGORITHMS:
            raise ValueError(
                "CostModelConfig.default_collective_algorithm must be one of "
                f"{COLLECTIVE_ALGORITHMS}, got {self.default_collective_algorithm!r}"
            )

    @classmethod
    def from_deployment(cls, deployment: Mapping[str, Any] | None, **overrides: Any) -> CostModelConfig:
        """Build a config from ``deployment["fusions"]`` flags (explicit overrides win)."""
        fusions = (deployment or {}).get("fusions") or {}
        values: dict[str, Any] = {
            "enable_launch_floor": bool(fusions.get("enable_launch_floor", False)),
            "enable_comm_sm_contention": bool(fusions.get("enable_comm_sm_contention", False)),
        }
        values.update(overrides)
        return cls(**values)


@dataclass
class OpCostResult:
    node_id: str
    repeat: int
    flops: float
    hbm_weight_bytes: float
    hbm_act_kv_bytes: float
    comm_bytes: float
    t_compute_ms: float
    t_hbm_ms: float
    t_comm_ms: float
    t_launch_ms: float
    t_layer_ms: float
    t_total_ms: float
    bound_type: str  # "compute" | "hbm" | "comm" | "launch"
    op_type: str = ""
    name: str | None = None
    layer_group_id: str | None = None
    compute_dtype: str | None = None
    effective_compute_dtype: str | None = None
    requires_dequant: bool = False
    eta_compute: float = 1.0
    eta_hbm: float = 1.0
    comm_sm_fraction: float = 0.0
    collective_algorithm: str | None = None
    #: ``{bound: t_calibrated_ms - t_ideal_ms}`` per layer (all zeros in ideal mode).
    gap_breakdown: dict[str, float] = field(default_factory=dict)
    members: list[OpCostResult] = field(default_factory=list)

    def bound_breakdown(self) -> dict[str, float]:
        return {
            "compute": self.t_compute_ms,
            "hbm": self.t_hbm_ms,
            "comm": self.t_comm_ms,
            "launch": self.t_launch_ms,
        }


# --------------------------------------------------------------------------- #
# FLOPs rule registry                                                         #
# --------------------------------------------------------------------------- #
FlopsRule = Callable[[SimNode, Mapping[str, int]], float]
_FLOPS_RULES: dict[str, FlopsRule] = {}


def _op_key(op_type: OpType | str) -> str:
    return op_type.value if isinstance(op_type, OpType) else str(op_type)


def register_flops_rule(op_type: OpType | str, rule: FlopsRule, *, overwrite: bool = True) -> None:
    """Register ``rule(node, bindings) -> logical FLOPs`` for ``op_type``."""
    key = _op_key(op_type)
    if key in _FLOPS_RULES and not overwrite:
        raise ValueError(f"FLOPs rule for {key!r} already registered")
    _FLOPS_RULES[key] = rule


def get_flops_rule(op_type: OpType | str) -> FlopsRule | None:
    return _FLOPS_RULES.get(_op_key(op_type))


def _numel(t: TensorMeta, b: Mapping[str, int]) -> int:
    return t.numel(b)


def _rows(t: TensorMeta, b: Mapping[str, int]) -> float:
    if not t.shape:
        return 1.0
    last = evaluate_dimension(t.shape[-1], b)
    return _numel(t, b) / last if last else 0.0


def _gemm_flops(node: SimNode, b: Mapping[str, int]) -> float:
    if not node.inputs:
        return 0.0
    rows = _rows(node.inputs[0], b)
    if node.weights:
        return 2.0 * rows * sum(_numel(w, b) for w in node.weights)
    if len(node.inputs) >= 2:
        return 2.0 * rows * _numel(node.inputs[1], b)
    return 0.0


def _output_numel(node: SimNode, b: Mapping[str, int]) -> float:
    return float(sum(_numel(t, b) for t in node.outputs))


def _zero(node: SimNode, b: Mapping[str, int]) -> float:
    return 0.0


def _attr_number(value: Any, b: Mapping[str, int], where: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{where} must be a number or expression, got {value!r}")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        return float(evaluate_shape_expr(value, b))
    raise ValueError(f"{where} must be a number or expression, got {value!r}")


def kv_cache_inputs(node: SimNode) -> list[TensorMeta]:
    """KV-cache tensors declared on an attention node.

    ``attributes["kv_cache_inputs"]`` (list of input names) wins; otherwise any
    input with >= 3 dimensions is a KV cache (canonical ``[batch, seq, ...,
    feature]`` cache layout, while in-step activations are token-flattened
    ``[rows, feature]``).
    """
    names = node.attributes.get("kv_cache_inputs")
    if isinstance(names, (list, tuple)):
        wanted = {str(n) for n in names}
        return [t for t in node.inputs if t.name in wanted]
    return [t for t in node.inputs[1:] if len(t.shape) >= 3]


def _attention_flops(node: SimNode, b: Mapping[str, int]) -> float:
    if not node.inputs:
        return 0.0
    attrs = node.attributes
    q_rows = _rows(node.inputs[0], b)
    if "kv_len" in attrs:
        kv = _attr_number(attrs["kv_len"], b, f"{node.node_id}.kv_len")
    else:
        selected = [t for t in node.inputs[1:] if t.dtype in _INT_DTYPES and t.shape]
        caches = kv_cache_inputs(node)
        if selected:
            kv = float(evaluate_dimension(selected[0].shape[-1], b))
        elif caches:
            c = caches[0]
            outer = evaluate_dimension(c.shape[0], b) * evaluate_dimension(c.shape[-1], b)
            kv = _numel(c, b) / outer if outer else 0.0
        else:
            kv = q_rows
    window = attrs.get("window_size")
    if window is not None:
        kv = min(kv, _attr_number(window, b, f"{node.node_id}.window_size"))
    heads = attrs.get("num_q_heads")
    if heads is not None and attrs.get("head_dim") is not None:
        d = float(heads) * float(attrs["head_dim"])
    elif heads is not None and attrs.get("kv_lora_rank") is not None:
        d = float(heads) * (float(attrs["kv_lora_rank"]) + float(attrs.get("qk_rope_head_dim", 0)))
    elif node.outputs and node.outputs[0].shape:
            d = float(evaluate_dimension(node.outputs[0].shape[-1], b))
    else:
        d = 0.0
    return 4.0 * q_rows * kv * d


for _op in ("gemm", "lm_head", "grouped_gemm", "moe_fused"):
    register_flops_rule(_op, _gemm_flops)
register_flops_rule("attention", _attention_flops)
for _op in ("norm", "activation", "elementwise", "embedding", "sparse_indexer", "moe_router", "custom"):
    register_flops_rule(_op, _output_numel)
for _op in ("collective", "kv_transfer", "memory_prefetch"):
    register_flops_rule(_op, _zero)


def compute_flops(node: SimNode, bindings: Mapping[str, int] | None = None) -> float:
    """Logical (un-sharded) per-layer FLOPs of a non-fused node."""
    b = dict(bindings or {})
    if "flops" in node.attributes:
        return _attr_number(node.attributes["flops"], b, f"{node.node_id}.flops")
    rule = get_flops_rule(node.op_type)
    if rule is None:
        return _output_numel(node, b)
    return float(rule(node, b))


def gemm_mnk(node: SimNode, bindings: Mapping[str, int]) -> tuple[float, float, float] | None:
    """``(M, N, K)`` of a GEMM-like node for calibration lookup (None otherwise)."""
    if _op_key(node.op_type) not in ("gemm", "lm_head", "grouped_gemm", "moe_fused"):
        return None
    if not node.inputs or not node.inputs[0].shape:
        return None
    k = float(evaluate_dimension(node.inputs[0].shape[-1], bindings))
    m = _rows(node.inputs[0], bindings)
    operand = node.weights[0] if node.weights else (node.inputs[1] if len(node.inputs) > 1 else None)
    if operand is None or k <= 0:
        return None
    n = _numel(operand, bindings) / k
    return (m, n, k)


# --------------------------------------------------------------------------- #
# Collective alpha/beta model                                                 #
# --------------------------------------------------------------------------- #
def collective_time_s(
    kind: str,
    n_bytes: float,
    p: int,
    route: FabricRoute | None,
    algorithm: str = "auto",
    count: float = 1.0,
) -> tuple[float, str | None]:
    """Return ``(seconds, algorithm_used)`` for one collective.

    ``alpha = route.latency_us`` (s: *1e-6), ``B = route.effective_bw_gbps * 1e9``.

    * ``all_reduce`` ring ``2(p-1)a + 2(p-1)/p * n/B``; tree
      ``2*ceil(log2 p)*(a + n/B)``; ``auto`` = min (ties -> ring).
    * ``all_gather`` / ``reduce_scatter`` / ``all_to_all``: ``(p-1)a + (p-1)/p * n/B``.
    * ``p2p`` / ``kv_transfer``: ``(a + n/B) * count``.
    * ``p <= 1`` (or no route) => 0.
    """
    if p <= 1 or route is None:
        return 0.0, None
    alpha = route.latency_us * 1e-6
    bw = route.effective_bw_gbps * 1e9
    if bw <= 0:
        raise ValueError(f"Fabric route has non-positive bandwidth {route.effective_bw_gbps} GB/s")
    beta = n_bytes / bw
    if kind == "all_reduce":
        if algorithm not in COLLECTIVE_ALGORITHMS:
            raise ValueError(f"collective_algorithm must be one of {COLLECTIVE_ALGORITHMS}, got {algorithm!r}")
        ring = 2.0 * (p - 1) * alpha + 2.0 * (p - 1) / p * beta
        tree = 2.0 * math.ceil(math.log2(p)) * (alpha + beta)
        if algorithm == "ring":
            return ring, "ring"
        if algorithm == "tree":
            return tree, "tree"
        return (ring, "ring") if ring <= tree else (tree, "tree")
    if kind in ("all_gather", "reduce_scatter", "all_to_all"):
        return (p - 1) * alpha + (p - 1) / p * beta, None
    if kind in ("p2p", "kv_transfer"):
        return (alpha + beta) * count, None
    raise ValueError(f"Unknown collective_kind {kind!r}")


# --------------------------------------------------------------------------- #
# Sharding helpers                                                            #
# --------------------------------------------------------------------------- #
def per_rank(node: SimNode) -> dict[str, int]:
    """``execution["sharding"]["per_rank"]`` divisors (all 1 on un-lowered graphs)."""
    sharding = node.execution.get("sharding") if isinstance(node.execution, Mapping) else None
    pr = sharding.get("per_rank") if isinstance(sharding, Mapping) else None
    out = {"weights": 1, "compute": 1, "activations": 1}
    if isinstance(pr, Mapping):
        for key in out:
            value = pr.get(key, 1)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ValueError(f"node {node.node_id!r}: invalid per_rank.{key} = {value!r}")
            out[key] = int(value)
    return out


def _tensor_bytes(tensors: list[TensorMeta], b: Mapping[str, int]) -> float:
    return float(sum(t.nbytes(b) for t in tensors))


def node_weight_bytes(node: SimNode, b: Mapping[str, int]) -> float:
    """Per-rank resident weight bytes of one layer instance (members for fused nodes)."""
    members = _members(node)
    if members:
        return sum(node_weight_bytes(m, b) for m in members)
    return _tensor_bytes(node.weights, b) / per_rank(node)["weights"]


def node_activation_bytes(node: SimNode, b: Mapping[str, int]) -> float:
    """Per-rank boundary activation bytes (inputs + outputs) of one node.

    For fused supernodes only tensors crossing the fusion boundary are counted
    (see :func:`fused_boundary_activation_bytes`); megakernel-local intermediates
    never touch HBM.
    """
    if _members(node):
        return sum(fused_boundary_activation_bytes(node, b))
    return (_tensor_bytes(node.inputs, b) + _tensor_bytes(node.outputs, b)) / per_rank(node)[
        "activations"
    ]


def flatten_fused_members(node: SimNode, _prefetch: bool = False) -> list[tuple[SimNode, bool]]:
    """Leaf members of a (possibly nested) fused supernode in topological order.

    Returns ``(leaf, prefetch)`` pairs; ``prefetch`` is true when the leaf sits
    under any ``fusion_kind == "prefetch"`` supernode (billed to HBM only).
    """
    prefetch = _prefetch or node.attributes.get("fusion_kind") == "prefetch"
    out: list[tuple[SimNode, bool]] = []
    for m in _members(node):
        if _members(m):
            out.extend(flatten_fused_members(m, prefetch))
        else:
            out.append((m, prefetch))
    return out


def fused_boundary_activation_bytes(node: SimNode, b: Mapping[str, int]) -> list[float]:
    """Per-leaf share of a fused supernode's boundary activation bytes (per rank).

    Boundary rule (mirrors the M1-03 fusion contract, applied to the flattened
    leaves so nested supernodes and hand-built containers behave identically):

    * a leaf input counts iff no *earlier* leaf of the group produced it (each
      external tensor is counted once, by its first consumer);
    * a leaf output counts iff it is a declared output of the supernode (when the
      supernode declares outputs) or, otherwise, no *later* leaf consumes it;
    * each counted tensor is divided by the ``per_rank.activations`` divisor of the
      leaf that reads/writes it, preserving per-member sharding semantics.
    """
    leaves = [leaf for leaf, _ in flatten_fused_members(node)]
    declared_out = {t.name for t in node.outputs}
    produced: set[str] = set()
    seen_in: set[str] = set()
    seen_out: set[str] = set()
    later_consumed: list[set[str]] = []
    acc: set[str] = set()
    for leaf in reversed(leaves):
        later_consumed.append(set(acc))
        acc |= {t.name for t in leaf.inputs}
    later_consumed.reverse()
    shares: list[float] = []
    for i, leaf in enumerate(leaves):
        div = per_rank(leaf)["activations"]
        total = 0.0
        for t in leaf.inputs:
            if t.name in produced or t.name in seen_in:
                continue
            seen_in.add(t.name)
            total += t.nbytes(b)
        for t in leaf.outputs:
            produced.add(t.name)
            if t.name in seen_out:
                continue
            external = t.name in declared_out if declared_out else t.name not in later_consumed[i]
            if external:
                seen_out.add(t.name)
                total += t.nbytes(b)
        shares.append(total / div)
    return shares


def node_kv_cache_bytes(node: SimNode, b: Mapping[str, int]) -> float:
    """Per-rank, per-layer KV-cache bytes declared by attention nodes (members included)."""
    members = _members(node)
    if members:
        return sum(node_kv_cache_bytes(m, b) for m in members)
    if node.op_type is not OpType.ATTENTION:
        return 0.0
    return _tensor_bytes(kv_cache_inputs(node), b) / per_rank(node)["activations"]


def _members(node: SimNode) -> list[SimNode]:
    if node.op_type is not OpType.FUSED_SUPERNODE:
        return []
    raw = node.attributes.get("members")
    if not isinstance(raw, list):
        return []
    return [SimNode.from_dict(m) for m in raw]


# --------------------------------------------------------------------------- #
# The cost model                                                              #
# --------------------------------------------------------------------------- #
def _argmax_bound(values: Mapping[str, float]) -> str:
    best = BOUND_TYPES[0]
    for bound in BOUND_TYPES[1:]:
        if values[bound] > values[best]:
            best = bound
    return best


class RooflineCostModel:
    """Per-op 4-way bound cost model bound to one chip / role placement.

    Parameters
    ----------
    topology:
        :class:`ClusterTopology` (chip profiles + fabric routing).
    chip_name:
        Chip profile the role runs on.
    config:
        :class:`CostModelConfig`.
    bindings:
        Integer symbol bindings used to evaluate any remaining symbolic shapes
        or ``attributes["flops"]`` expressions.
    role_placements:
        ``{role: [RankPlacement, ...]}`` for collective / P->D routing.
    role:
        Role whose placements route this graph's collectives.
    graph:
        Optional lowered graph (resolves ``kv_source_nodes`` of inserted
        ``kv_transfer`` nodes that carry no explicit payload tensors).
    """

    def __init__(
        self,
        topology: ClusterTopology,
        chip_name: str,
        config: CostModelConfig | None = None,
        *,
        bindings: Mapping[str, int] | None = None,
        role_placements: Mapping[str, list[RankPlacement]] | None = None,
        role: str | None = None,
        graph: SimGraph | None = None,
        default_kv_fabric: str = "auto",
    ) -> None:
        self.topology = topology
        self.chip_name = chip_name
        self.chip = topology.chip_profiles.get(chip_name)
        if self.chip is None:
            raise ValueError(f"Unknown chip profile {chip_name!r}")
        self.config = config or CostModelConfig()
        self.bindings: dict[str, int] = dict(bindings or {})
        self.role_placements = dict(role_placements or {})
        self.role = role
        self.graph = graph
        self.default_kv_fabric = default_kv_fabric
        hbm = self.chip.get("hbm") or {}
        self.hbm_bw = float(hbm.get("bandwidth_tbps", 0.0) or 0.0) * 1e12
        self.hbm_capacity_bytes = float(hbm.get("capacity_gb", 0.0) or 0.0) * 1e9
        self.launch_s = float(self.chip.get("launch_overhead_us", 0.0) or 0.0) * 1e-6
        self._route_cache: dict[tuple[Any, ...], FabricRoute] = {}

    # ------------------------------------------------------------------ #
    def _eta(self, node: SimNode) -> tuple[float, float]:
        if self.config.mode == MODE_IDEAL:
            return 1.0, 1.0
        return resolve_efficiency(
            self.chip,
            MODE_CALIBRATED,
            gemm_mnk(node, self.bindings),
            self.config.calibration_profiles,
        )

    def _group_placements(self, p: int, axis: str | None) -> list[RankPlacement]:
        """Rank group of size ``p`` for ``axis`` within the active role.

        TP / EP / CP / DP groups are the innermost contiguous ranks
        ``[0, p)``; PP stages are outermost, so a PP group strides the role's
        ranks (``0, n/p, 2n/p, ...``).
        """
        placements = self.role_placements.get(self.role or "", [])
        if not placements:
            raise ValueError(
                f"No rank placements for role {self.role!r}; cannot route a {axis or ''} collective"
            )
        n = len(placements)
        if p > n:
            raise ValueError(f"Collective group_size {p} exceeds the {n} ranks of role {self.role!r}")
        if axis == "pp":
            stride = n // p
            return [placements[i * stride] for i in range(p)]
        return placements[:p]

    def _collective_route(self, p: int, axis: str | None, fabric: str) -> FabricRoute:
        key = ("coll", self.role, p, axis, fabric)
        if key not in self._route_cache:
            self._route_cache[key] = self.topology.route_collective(
                self._group_placements(p, axis), fabric_override=fabric
            )
        return self._route_cache[key]

    def _p2d_route(self, src: str, dst: str, fabric: str) -> FabricRoute:
        key = ("p2d", src, dst, fabric)
        if key not in self._route_cache:
            self._route_cache[key] = self.topology.route_p2d(
                self.role_placements[src], self.role_placements[dst], fabric_override=fabric
            )
        return self._route_cache[key]

    def _kv_payload_bytes(self, node: SimNode) -> float:
        if node.inputs:
            return _tensor_bytes(node.inputs, self.bindings) / per_rank(node)["activations"]
        # Inserted P->D transfer without payload tensors: derive from the KV
        # caches declared on its prefill-side source attention nodes.
        sources = node.attributes.get("kv_source_nodes") or []
        if self.graph is None or not sources:
            return 0.0
        by_id = {n.node_id: n for n in self.graph.nodes}
        total = 0.0
        for sid in sources:
            src = by_id.get(str(sid))
            if src is not None:
                total += node_kv_cache_bytes(src, self.bindings) * self.graph.effective_repeat(src)
        return total

    def _comm(self, node: SimNode) -> tuple[float, float, str | None]:
        """Return ``(seconds, payload_bytes, algorithm)`` for a comm op."""
        op = _op_key(node.op_type)
        attrs = node.attributes
        if op == "collective":
            kind = str(attrs.get("collective_kind", ""))
            p = int(attrs.get("group_size", 1) or 1)
            n_bytes = _tensor_bytes(node.inputs, self.bindings) / per_rank(node)["activations"]
            if p <= 1:
                return 0.0, n_bytes, None
            route = self._collective_route(p, attrs.get("parallelism"), str(attrs.get("fabric", "auto")))
            algorithm = str(attrs.get("collective_algorithm", self.config.default_collective_algorithm))
            count = float(attrs.get("count", 1) or 0) if kind == "p2p" else 1.0
            seconds, used = collective_time_s(kind, n_bytes, p, route, algorithm, count)
            return seconds, n_bytes, used
        if op == "kv_transfer":
            n_bytes = self._kv_payload_bytes(node)
            src, dst = attrs.get("src_role"), attrs.get("dst_role")
            if not src or not dst or src == dst:
                return 0.0, n_bytes, None  # co-located KV: no fabric transfer
            if src not in self.role_placements or dst not in self.role_placements:
                raise ValueError(
                    f"kv_transfer {node.node_id!r}: roles {src!r} -> {dst!r} lack rank placements"
                )
            fabric = str(attrs.get("fabric") or self.default_kv_fabric)
            route = self._p2d_route(str(src), str(dst), fabric)
            count = float(attrs.get("count", 1) or 0)
            seconds, _ = collective_time_s("kv_transfer", n_bytes, 2, route, "auto", count)
            return seconds, n_bytes, None
        return 0.0, 0.0, None

    # ------------------------------------------------------------------ #
    def _raw_bounds(
        self, node: SimNode, eta_c: float, eta_h: float, act_bytes: float | None = None
    ) -> dict[str, Any]:
        """Raw per-layer bounds; ``act_bytes`` overrides the node's own in/out bytes
        (used for fused members, which are billed boundary bytes only)."""
        b = self.bindings
        pr = per_rank(node)
        try:
            flops = compute_flops(node, b) / pr["compute"]
            w_bytes = _tensor_bytes(node.weights, b) / pr["weights"]
            if act_bytes is None:
                act_bytes = (
                    _tensor_bytes(node.inputs, b) + _tensor_bytes(node.outputs, b)
                ) / pr["activations"]
        except ValueError as exc:
            raise ValueError(f"Cannot cost node {node.node_id!r}: {exc}") from exc
        res = None
        t_compute = 0.0
        if flops > 0:
            res = self.topology.resolve_precision(self.chip_name, node.compute_dtype)
            t_compute = flops / (res.compute_pflops * 1e15 * eta_c)
        if self.hbm_bw <= 0:
            raise ValueError(f"Chip {self.chip_name!r} has no positive hbm.bandwidth_tbps")
        t_hbm = (w_bytes + act_bytes) / (self.hbm_bw * eta_h)
        t_comm, comm_bytes, algorithm = self._comm(node)
        return {
            "flops": flops,
            "w_bytes": w_bytes,
            "act_bytes": act_bytes,
            "comm_bytes": comm_bytes,
            "compute": t_compute,
            "hbm": t_hbm,
            "comm": t_comm,
            "res": res,
            "algorithm": algorithm,
        }

    def _contention(self, node: SimNode) -> float:
        if not self.config.enable_comm_sm_contention:
            return 0.0
        frac = float(node.execution.get("comm_sm_fraction", 0.0) or 0.0)
        if not 0.0 <= frac < 1.0:
            raise ValueError(f"node {node.node_id!r}: comm_sm_fraction must be in [0, 1), got {frac}")
        return frac

    def _launch(self) -> float:
        return self.launch_s if self.config.enable_launch_floor else 0.0

    def _result(
        self,
        node: SimNode,
        repeat: int,
        raw: Mapping[str, Any],
        ideal: Mapping[str, float],
        eta: tuple[float, float],
        members: list[OpCostResult] | None = None,
    ) -> OpCostResult:
        frac = self._contention(node)
        scale = 1.0 / (1.0 - frac)
        bounds = {
            "compute": raw["compute"] * scale,
            "hbm": raw["hbm"],
            "comm": raw["comm"],
            "launch": self._launch(),
        }
        ideal_bounds = {
            "compute": ideal["compute"] * scale,
            "hbm": ideal["hbm"],
            "comm": ideal["comm"],
            "launch": bounds["launch"],
        }
        bound = _argmax_bound(bounds)
        t_layer_ms = bounds[bound] * 1e3
        t_ideal_ms = max(ideal_bounds.values()) * 1e3
        gap = {k: (bounds[k] - ideal_bounds[k]) * 1e3 for k in BOUND_TYPES}
        gap["op"] = t_layer_ms - t_ideal_ms
        res = raw.get("res")
        return OpCostResult(
            node_id=node.node_id,
            repeat=repeat,
            flops=raw["flops"],
            hbm_weight_bytes=raw["w_bytes"],
            hbm_act_kv_bytes=raw["act_bytes"],
            comm_bytes=raw["comm_bytes"],
            t_compute_ms=bounds["compute"] * 1e3,
            t_hbm_ms=bounds["hbm"] * 1e3,
            t_comm_ms=bounds["comm"] * 1e3,
            t_launch_ms=bounds["launch"] * 1e3,
            t_layer_ms=t_layer_ms,
            t_total_ms=t_layer_ms * repeat,
            bound_type=bound,
            op_type=_op_key(node.op_type),
            name=node.name,
            layer_group_id=node.layer_group_id,
            compute_dtype=node.compute_dtype,
            effective_compute_dtype=res.effective_compute_dtype if res is not None else None,
            requires_dequant=bool(raw.get("requires_dequant", res.requires_dequant if res else False)),
            eta_compute=eta[0],
            eta_hbm=eta[1],
            comm_sm_fraction=frac,
            collective_algorithm=raw.get("algorithm"),
            gap_breakdown=gap,
            members=list(members or []),
        )

    def cost_node(self, node: SimNode, repeat: int = 1) -> OpCostResult:
        """Cost one lowered node (per rank, per layer; ``t_total = t_layer * repeat``)."""
        if _members(node):
            return self._cost_fused(node, repeat)
        eta = self._eta(node)
        raw = self._raw_bounds(node, *eta)
        ideal = raw if eta == (1.0, 1.0) else self._raw_bounds(node, 1.0, 1.0)
        return self._result(node, repeat, raw, ideal, eta)

    def _cost_fused(self, node: SimNode, repeat: int) -> OpCostResult:
        """Megakernel cost: Σ member bounds per resource, launch once, max over bounds.

        Members are the flattened leaves (nested supernodes are recursed into).
        Each leaf is billed only its share of the boundary activation bytes
        (:func:`fused_boundary_activation_bytes`), so intra-group intermediates add
        no HBM traffic. ``members`` in the result are these in-fusion contributions.
        """
        leaves = flatten_fused_members(node)
        try:
            shares = fused_boundary_activation_bytes(node, self.bindings)
        except ValueError as exc:
            raise ValueError(f"Cannot cost node {node.node_id!r}: {exc}") from exc
        member_results: list[OpCostResult] = []
        sums = {k: 0.0 for k in ("flops", "w_bytes", "act_bytes", "comm_bytes", "compute", "hbm", "comm")}
        ideal = {"compute": 0.0, "hbm": 0.0, "comm": 0.0}
        requires_dequant = False
        effective = None
        algorithms: list[str] = []
        for (m, prefetch), share in zip(leaves, shares, strict=True):
            eta = self._eta(m)
            raw = self._raw_bounds(m, *eta, act_bytes=share)
            raw_ideal = raw if eta == (1.0, 1.0) else self._raw_bounds(m, 1.0, 1.0, act_bytes=share)
            if prefetch:
                raw = {**raw, "compute": 0.0, "comm": 0.0}
                raw_ideal = {**raw_ideal, "compute": 0.0, "comm": 0.0}
            member_results.append(self._result(m, repeat, raw, raw_ideal, eta))
            for k in sums:
                sums[k] += raw[k]
            for k in ideal:
                ideal[k] += raw_ideal[k]
            if raw.get("res") is not None:
                requires_dequant = requires_dequant or raw["res"].requires_dequant
                effective = effective or raw["res"]
            if raw.get("algorithm"):
                algorithms.append(raw["algorithm"])
        raw_total: dict[str, Any] = {
            **sums,
            "res": effective,
            "algorithm": algorithms[0] if len(set(algorithms)) == 1 else None,
            "requires_dequant": requires_dequant,
        }
        etas = [(r.eta_compute, r.eta_hbm) for r in member_results]
        eta_view = etas[0] if etas and len(set(etas)) == 1 else (1.0, 1.0)
        return self._result(node, repeat, raw_total, ideal, eta_view, member_results)


__all__ = [
    "BOUND_TYPES",
    "COLLECTIVE_ALGORITHMS",
    "CostModelConfig",
    "OpCostResult",
    "RooflineCostModel",
    "collective_time_s",
    "compute_flops",
    "flatten_fused_members",
    "fused_boundary_activation_bytes",
    "gemm_mnk",
    "get_flops_rule",
    "kv_cache_inputs",
    "node_activation_bytes",
    "node_kv_cache_bytes",
    "node_weight_bytes",
    "per_rank",
    "register_flops_rule",
]
