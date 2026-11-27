"""TP/DP/EP/PP/CP sharding annotation and collective / KV-transfer injection (M1-03).

The pass **never rewrites tensor shapes**.  Instead every node receives::

    execution["sharding"] = {
        "role", "tp", "dp", "ep", "pp", "cp",
        "per_rank": {"weights": int, "compute": int, "activations": int},
    }

where ``per_rank.*`` are integer divisors turning the logical (whole-model)
quantity into the per-GPU quantity.  Divisors come from :data:`SHARDING_RULES`
(op type -> parallel factors per quantity):

=================  ===============  ==============  ==============
op type            weights          compute         activations
=================  ===============  ==============  ==============
gemm, lm_head      tp               tp*cp           tp*cp
attention          tp               tp*cp           tp*cp
sparse_indexer     tp               tp*cp           tp*cp
activation         tp               tp*cp           tp*cp
grouped_gemm,      expert           expert*cp       expert*cp
moe_fused
embedding          tp               cp              cp
moe_router, norm,  1                cp              cp
elementwise,
custom
collective,        1                1               1
kv_transfer,
memory_prefetch
=================  ===============  ==============  ==============

* ``expert`` = ``max(tp, ep)`` when one degree divides the other (EP groups are
  carved out of the TP group, or DP-attention + EP), else ``tp * ep``.
* DP divides nothing: replicas are independent.
* CP partitions the token/sequence dimension, so it divides the compute and
  activations of every token-wise op (attention sequence compute included).
* PP: nodes inside a layer group whose ``repeat >= pp`` additionally divide all
  three quantities by ``pp`` (the layer stack is split across stages).
* ``activation`` ops sit between a column- and a row-parallel GEMM, hence ``tp``.
* A ``fused_supernode`` takes the divisors of its expert-compute member if any,
  else its first weight-bearing compute member, else its first compute member; every entry of
  ``attributes["members"]`` is annotated individually as well, and the cost
  model should prefer the member-level annotation.

Collectives (inserted only when the degree is > 1 and an equivalent collective
is not already on that edge; pre-existing ones are annotated instead) all end up
with ``attributes["collective_kind" | "parallelism" | "group_size"]``:

* **TP** ``all_reduce`` on the block branch feeding each residual add.  A residual
  add is an ``elementwise`` node with >= 2 inputs where one input is the block's
  input stream (the skip): a floating tensor of the join's shape, produced by a
  graph node that is an ancestor of another input's producer (delivered by an
  in-edge or, under layer-template folding, undelivered).  Model inputs (token
  positions, masks, KV caches), index dtypes and shape-mismatched operands never
  qualify (Issue #43).  The branch between the skip and the join must contain
  TP-sharded compute.
* **EP** ``all_to_all`` dispatch before and combine after expert compute
  (``grouped_gemm`` / ``moe_fused``).
* **PP** one ``p2p`` per layer-group boundary (``attributes["count"] = pp - 1``).
* **CP** ``all_gather`` feeding each attention node.
* **P-D** (``mode == "pd_disaggregated"``) a ``kv_transfer`` node from the
  prefill-side attention nodes, annotated from ``deployment["kv_cache"]``.
"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping
from typing import Any

from roofsim.ir.kv_cache import kv_cache_inputs
from roofsim.ir.simgraph import OpType, SimEdge, SimGraph, SimNode, TensorMeta
from roofsim.passes._graph import (
    DATA_EDGE_KINDS,
    ancestors,
    clone_graph,
    interpose_node,
    is_collective,
    member_dicts,
    member_op_types,
    node_map,
    op_value,
    unique_node_id,
)
from roofsim.passes.base import GraphPass

PARALLEL_AXES: tuple[str, ...] = ("tp", "dp", "ep", "pp", "cp")

#: op type -> (weights factors, compute factors, activations factors)
SHARDING_RULES: dict[str, tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {
    "gemm": (("tp",), ("tp", "cp"), ("tp", "cp")),
    "lm_head": (("tp",), ("tp", "cp"), ("tp", "cp")),
    "attention": (("tp",), ("tp", "cp"), ("tp", "cp")),
    "sparse_indexer": (("tp",), ("tp", "cp"), ("tp", "cp")),
    "activation": (("tp",), ("tp", "cp"), ("tp", "cp")),
    "grouped_gemm": (("expert",), ("expert", "cp"), ("expert", "cp")),
    "moe_fused": (("expert",), ("expert", "cp"), ("expert", "cp")),
    "embedding": (("tp",), ("cp",), ("cp",)),
    "moe_router": ((), ("cp",), ("cp",)),
    "norm": ((), ("cp",), ("cp",)),
    "elementwise": ((), ("cp",), ("cp",)),
    "custom": ((), ("cp",), ("cp",)),
    "collective": ((), (), ()),
    "kv_transfer": ((), (), ()),
    "memory_prefetch": ((), (), ()),
}

#: Default parallelism axis for a pre-existing collective lacking ``parallelism``.
DEFAULT_COLLECTIVE_AXIS: dict[str, str] = {
    "all_reduce": "tp",
    "reduce_scatter": "tp",
    "all_to_all": "ep",
    "all_gather": "cp",
    "p2p": "pp",
}

_COMM_OPS = frozenset({"collective", "kv_transfer", "memory_prefetch"})
_EXPERT_OPS = frozenset({"grouped_gemm", "moe_fused"})
_TP_COMPUTE_OPS = frozenset({"gemm", "grouped_gemm", "moe_fused", "attention", "lm_head"})
_BINDING_RE = re.compile(r"^\s*([^:\s]+)\s*:\s*(.+?)\s*$")


# --------------------------------------------------------------------------- #
# Deployment validation                                                       #
# --------------------------------------------------------------------------- #
def _count_binding_ranks(bindings: list[str]) -> int | None:
    """Count ranks from explicit ``node:<gpus>`` selectors (None if unresolvable)."""
    total = 0
    seen: set[tuple[str, int]] = set()
    for raw in bindings:
        if not isinstance(raw, str):
            raise ValueError(f"Rank binding must be a string, got {raw!r}")
        match = _BINDING_RE.match(raw)
        if match is None or match.group(2) == "*":
            return None  # whole-node binding: needs a topology to resolve
        node_id, selector = match.groups()
        for token in selector.split(","):
            token = token.strip()
            try:
                if "-" in token:
                    lo_s, hi_s = token.split("-", 1)
                    lo, hi = int(lo_s), int(hi_s)
                    if lo > hi:
                        raise ValueError
                    ids = range(lo, hi + 1)
                else:
                    ids = range(int(token), int(token) + 1)
            except ValueError:
                raise ValueError(f"Rank binding {raw!r} has invalid GPU selector {token!r}") from None
            for gpu in ids:
                if (node_id, gpu) in seen:
                    raise ValueError(f"Rank binding {raw!r} allocates GPU {node_id}:{gpu} twice")
                seen.add((node_id, gpu))
                total += 1
    return total


def resolve_role(deployment: Mapping[str, Any], role: str | None) -> tuple[str, dict[str, Any]]:
    roles = deployment.get("roles")
    if not isinstance(roles, Mapping) or not roles:
        raise ValueError("deployment must declare a non-empty 'roles' mapping")
    if role is None:
        if len(roles) != 1:
            raise ValueError(
                f"context['role'] is required for multi-role deployments; roles: {sorted(roles)}"
            )
        role = next(iter(roles))
    if role not in roles:
        raise ValueError(f"Role {role!r} not found in deployment roles {sorted(roles)}")
    return role, dict(roles[role])


def parallel_degrees(role_cfg: Mapping[str, Any]) -> dict[str, int]:
    degrees: dict[str, int] = {}
    for axis in PARALLEL_AXES:
        value = role_cfg.get(axis, 1)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"Parallel degree {axis!r} must be a positive integer, got {value!r}")
        degrees[axis] = value
    return degrees


def expected_world_size(degrees: Mapping[str, int]) -> int:
    """Ranks a role needs: ``lcm(tp*dp*cp, ep) * pp``.

    Expert parallelism shares ranks with the attention ``tp*dp*cp`` group of each
    pipeline stage.  When ``ep`` is not already covered by that group (e.g.
    ``tp=1, dp=1, ep=8``) the stage is widened to ``lcm(tp*dp*cp, ep)`` ranks, the
    extra ranks acting as implicit attention-DP replicas.  When ``ep`` divides
    ``tp*dp*cp`` this reduces to the plain ``tp*dp*pp*cp``.
    """
    dense = degrees["tp"] * degrees["dp"] * degrees["cp"]
    return math.lcm(dense, degrees["ep"]) * degrees["pp"]


def validate_deployment_role(
    deployment: Mapping[str, Any],
    role: str | None,
    topology: Any = None,
) -> tuple[str, dict[str, Any], dict[str, int], int | None]:
    """Validate ``role`` of ``deployment``; return ``(role, cfg, degrees, n_ranks)``.

    Raises ``ValueError`` when the role is missing, a degree is invalid, ``ep``
    exceeds the bound rank count, or :func:`expected_world_size` disagrees with the
    ranks resolved from ``node_bindings`` (via ``topology.resolve_rank_bindings``
    when given; whole-node bindings without a topology skip the count check).
    """
    role, cfg = resolve_role(deployment, role)
    degrees = parallel_degrees(cfg)
    bindings = cfg.get("node_bindings")
    if not isinstance(bindings, list) or not bindings:
        raise ValueError(f"Role {role!r} must declare non-empty 'node_bindings'")
    if topology is not None:
        n_ranks: int | None = len(topology.resolve_rank_bindings(list(bindings)))
    else:
        n_ranks = _count_binding_ranks(list(bindings))
    if n_ranks is not None:
        if degrees["ep"] > n_ranks:
            raise ValueError(f"Role {role!r}: ep={degrees['ep']} exceeds the {n_ranks} bound ranks")
        world = expected_world_size(degrees)
        if world != n_ranks:
            raise ValueError(
                f"Role {role!r}: lcm(tp*dp*cp, ep)*pp = {world} (tp*dp*pp*cp = "
                f"{degrees['tp'] * degrees['dp'] * degrees['pp'] * degrees['cp']}) but "
                f"node_bindings resolve to {n_ranks} ranks"
            )
    return role, cfg, degrees, n_ranks


# --------------------------------------------------------------------------- #
# Divisors & annotation                                                       #
# --------------------------------------------------------------------------- #
def expert_divisor(tp: int, ep: int) -> int:
    hi, lo = max(tp, ep), min(tp, ep)
    return hi if hi % lo == 0 else tp * ep


def _factor(name: str, degrees: Mapping[str, int]) -> int:
    if name == "expert":
        return expert_divisor(degrees["tp"], degrees["ep"])
    return degrees[name]


def per_rank_divisors(
    op_type: str, degrees: Mapping[str, int], *, pp_split: bool = False
) -> dict[str, int]:
    rule = SHARDING_RULES.get(op_type, ((), ("cp",), ("cp",)))
    out: dict[str, int] = {}
    for key, factors in zip(("weights", "compute", "activations"), rule, strict=True):
        value = 1
        for f in factors:
            value *= _factor(f, degrees)
        if pp_split and op_type not in _COMM_OPS:
            value *= degrees["pp"]
        out[key] = value
    return out


def _supernode_divisor_source(members: list[dict]) -> str:
    """Op type whose divisors represent the supernode as a whole.

    Priority: expert compute (dominant weights of a MoE block), then the first
    weight-bearing compute member, then the first compute member.
    """
    for m in members:
        if m.get("op_type") in _EXPERT_OPS:
            return str(m.get("op_type"))
    for m in members:
        if m.get("weights") and m.get("op_type") not in _COMM_OPS:
            return str(m.get("op_type"))
    for m in members:
        if m.get("op_type") not in _COMM_OPS:
            return str(m.get("op_type"))
    return str(members[0].get("op_type")) if members else "custom"


def _collective_attrs(attrs: dict[str, Any], degrees: Mapping[str, int]) -> None:
    kind = attrs.get("collective_kind")
    if kind is None:
        return
    axis = attrs.get("parallelism") or DEFAULT_COLLECTIVE_AXIS.get(str(kind), "tp")
    attrs["parallelism"] = axis
    attrs["group_size"] = degrees.get(axis, 1)
    if kind == "p2p" and "count" not in attrs:
        attrs["count"] = max(degrees.get("pp", 1) - 1, 0)


def _sharding_record(
    role: str,
    degrees: Mapping[str, int],
    per_rank: dict[str, int],
    previous: Any,
) -> dict[str, Any]:
    rec: dict[str, Any] = {"role": role, **{a: degrees[a] for a in PARALLEL_AXES}}
    rec["per_rank"] = per_rank
    if isinstance(previous, Mapping) and previous.get("inserted_by"):
        rec["inserted_by"] = previous["inserted_by"]
    return rec


def _annotate_dict(
    node: dict[str, Any], role: str, degrees: Mapping[str, int], pp_split: bool
) -> None:
    """Annotate a node in dict form (used for supernode members, recursively)."""
    op = str(node.get("op_type"))
    attrs = node.setdefault("attributes", {})
    execution = node.setdefault("execution", {})
    members = attrs.get("members") if op == "fused_supernode" else None
    if isinstance(members, list):
        for m in members:
            _annotate_dict(m, role, degrees, pp_split)
        source = _supernode_divisor_source(members)
    else:
        source = op
    if op == "collective":
        _collective_attrs(attrs, degrees)
    execution["sharding"] = _sharding_record(
        role, degrees, per_rank_divisors(source, degrees, pp_split=pp_split), execution.get("sharding")
    )


def annotate_node(
    node: SimNode, role: str, degrees: Mapping[str, int], graph: SimGraph
) -> None:
    pp_split = False
    if node.layer_group_id is not None and degrees["pp"] > 1:
        group = graph.get_layer_group_map().get(node.layer_group_id)
        pp_split = group is not None and group.repeat >= degrees["pp"]
    data = {
        "op_type": op_value(node),
        "attributes": node.attributes,
        "execution": node.execution,
    }
    _annotate_dict(data, role, degrees, pp_split)


# --------------------------------------------------------------------------- #
# Structural queries                                                          #
# --------------------------------------------------------------------------- #
def _data_in_edges(graph: SimGraph, node_id: str) -> list[SimEdge]:
    return [e for e in graph.edges if e.dst == node_id and e.edge_kind in DATA_EDGE_KINDS]


def _data_out_edges(graph: SimGraph, node_id: str) -> list[SimEdge]:
    return [e for e in graph.edges if e.src == node_id and e.edge_kind in DATA_EDGE_KINDS]


def _producer_is(node: SimNode, kind: str, tensor_name: str | None) -> bool:
    """``node`` emits ``tensor_name`` from a collective of ``kind`` (or is one)."""
    if is_collective(node, kind):
        return True
    for m in reversed(member_dicts(node)):
        outs = {t.get("name") for t in m.get("outputs", [])}
        if tensor_name is None or tensor_name in outs:
            return m.get("op_type") == "collective" and (
                m.get("attributes", {}).get("collective_kind") == kind
            )
    return False


def _consumer_is(node: SimNode, kind: str, tensor_name: str | None) -> bool:
    if is_collective(node, kind):
        return True
    for m in member_dicts(node):
        ins = {t.get("name") for t in m.get("inputs", [])}
        if tensor_name is None or tensor_name in ins:
            return m.get("op_type") == "collective" and (
                m.get("attributes", {}).get("collective_kind") == kind
            )
    return False


def _has_ops(node: SimNode, ops: frozenset[str]) -> bool:
    return any(op in ops for op in member_op_types(node))


def _new_collective(
    graph: SimGraph,
    base_id: str,
    kind: str,
    axis: str,
    payload: TensorMeta,
    suffix: str,
    layer_group_id: str | None,
    group_size: int,
    pass_name: str,
    extra: Mapping[str, Any] | None = None,
) -> SimNode:
    attrs: dict[str, Any] = {"collective_kind": kind, "parallelism": axis, "group_size": group_size}
    attrs.update(extra or {})
    return SimNode(
        node_id=unique_node_id(graph, base_id),
        op_type=OpType.COLLECTIVE,
        inputs=[copy.deepcopy(payload)],
        outputs=[
            TensorMeta(
                name=f"{payload.name}__{suffix}",
                shape=list(payload.shape),
                dtype=payload.dtype,
                quant_recipe=payload.quant_recipe,
                bytes_per_elem=payload.bytes_per_elem,
            )
        ],
        name=base_id,
        layer_group_id=layer_group_id,
        attributes=attrs,
        execution={"sharding": {"inserted_by": pass_name}},
    )


def _payload(src: SimNode, dst: SimNode, tensor_name: str | None) -> TensorMeta | None:
    for t in list(src.outputs) + list(dst.inputs):
        if t.name == tensor_name:
            return t
    return None


def _splice(
    graph: SimGraph,
    edge: SimEdge,
    kind: str,
    axis: str,
    suffix: str,
    layer_group_id: str | None,
    degrees: Mapping[str, int],
    pass_name: str,
    extra: Mapping[str, Any] | None = None,
    *,
    only_edge_dst: bool = False,
) -> bool:
    nodes = node_map(graph)
    src, dst = nodes[edge.src], nodes[edge.dst]
    payload = _payload(src, dst, edge.tensor_name)
    if payload is None or edge.tensor_name is None:
        return False
    reroute = [
        e
        for e in graph.edges
        if e.src == edge.src and e.tensor_name == edge.tensor_name and e.edge_kind == edge.edge_kind
    ]
    if kind in ("all_reduce", "all_gather") or only_edge_dst:
        # only the branch / consumer that needs the collective; unrelated
        # consumers of the same tensor keep their original path.
        reroute = [e for e in reroute if e.dst == edge.dst] if only_edge_dst else [edge]
    new = _new_collective(
        graph,
        f"{edge.src}__{suffix}",
        kind,
        axis,
        payload,
        suffix,
        layer_group_id,
        degrees[axis],
        pass_name,
        extra,
    )
    interpose_node(graph, edge.src, edge.tensor_name, reroute, new)
    return True


# --------------------------------------------------------------------------- #
# Insertion rules                                                             #
# --------------------------------------------------------------------------- #
#: Index / mask dtypes: never a residual stream (token positions, ids, masks).
#: ``int8`` is deliberately absent: it can be a quantized activation stream.
_INDEX_DTYPE_RE = re.compile(r"^(bool|uint8|u?int(16|32|64))$")


def _stream_like(t: TensorMeta | None, out_shapes: list[list[Any]]) -> bool:
    """``t`` can be one operand of a residual add producing ``out_shapes``.

    A residual add sums two activations of the node's own output shape; index
    tensors (int positions, masks) and shape-changing operands do not qualify.
    """
    if t is None or _INDEX_DTYPE_RE.match(str(t.dtype).lower()):
        return False
    return not out_shapes or list(t.shape) in out_shapes


def _residual_split(graph: SimGraph, node: SimNode) -> tuple[list[SimEdge], set[str]]:
    """``(branch in-edges, skip producer ids)`` when ``node`` is a residual add.

    A residual add is an ``elementwise`` node with >= 2 inputs where one input
    (the *skip*) is the block's input stream: a stream-like tensor produced by
    a node of the graph that is a strict ancestor of another input's producer,
    i.e. the stream feeds the branch and also bypasses it.  The skip is either
    delivered by an in-edge, or undelivered (layer-template folding) but still
    produced by such an ancestor.  Tensors no node produces (model inputs such
    as token positions, masks, KV caches) never qualify.  The remaining
    stream-like in-edges are the branches.
    """
    if node.op_type is not OpType.ELEMENTWISE or len(node.inputs) < 2:
        return [], set()
    nodes = node_map(graph)
    out_shapes = [list(t.shape) for t in node.outputs]
    in_edges = _data_in_edges(graph, node.node_id)
    if not in_edges:
        return [], set()
    anc = {e.src: ancestors(graph, e.src) for e in in_edges}
    skip_srcs: set[str] = set()
    for e in in_edges:
        if not _stream_like(_payload(nodes[e.src], node, e.tensor_name), out_shapes):
            continue
        if any(e.src in anc[o.src] for o in in_edges if o.src != e.src):
            skip_srcs.add(e.src)
    delivered = {e.tensor_name for e in in_edges}
    skip_names: set[str | None] = set()
    undelivered = [t for t in node.inputs if t.name not in delivered and _stream_like(t, out_shapes)]
    if undelivered:
        names = {t.name for t in undelivered}
        branch_anc = set().union(*(anc[e.src] for e in in_edges if e.src not in skip_srcs))
        for n in graph.nodes:
            produced = names & {t.name for t in n.outputs}
            if produced and n.node_id != node.node_id and n.node_id in branch_anc:
                skip_srcs.add(n.node_id)
                skip_names |= produced
    if not skip_srcs:
        return [], set()
    skip_names |= {e.tensor_name for e in in_edges if e.src in skip_srcs}
    skip_shapes = [list(t.shape) for t in node.inputs if t.name in skip_names]
    branches = []
    for e in in_edges:
        payload = _payload(nodes[e.src], node, e.tensor_name)
        # a residual sums same-shape operands; an undeclared payload is kept
        # (``_splice`` declines it, as before)
        if e.src not in skip_srcs and (payload is None or _stream_like(payload, skip_shapes)):
            branches.append(e)
    return branches, skip_srcs


def _branch_has_tp_compute(graph: SimGraph, edge: SimEdge, residual: SimNode, skip_srcs: set[str]) -> bool:
    """The branch region between the skip stream and the join holds TP compute.

    The region is ``edge.src`` and its ancestors, minus the skip producers and
    their ancestors (upstream of the stream) and minus sibling in-edges that do
    not feed this branch.  Bounding by the skip stream (not by layer group) also
    covers joins attributed to the next layer's group (fused add + norm
    prologues of captured graphs).
    """
    nodes = node_map(graph)
    region = ancestors(graph, edge.src) | {edge.src}
    for src in skip_srcs:
        region -= ancestors(graph, src) | {src}
    for other in _data_in_edges(graph, residual.node_id):
        if other.src != edge.src and other.src not in region:
            region -= ancestors(graph, other.src) | {other.src}
    return any(_has_ops(nodes[nid], _TP_COMPUTE_OPS) for nid in region)


def _insert_tp(graph: SimGraph, degrees: Mapping[str, int], pass_name: str) -> None:
    for node in list(graph.nodes):
        branches, skip_srcs = _residual_split(graph, node)
        for edge in branches:
            src = node_map(graph)[edge.src]
            if _producer_is(src, "all_reduce", edge.tensor_name):
                continue
            if not _branch_has_tp_compute(graph, edge, node, skip_srcs):
                continue
            _splice(graph, edge, "all_reduce", "tp", "tp_all_reduce", node.layer_group_id, degrees, pass_name)


def _expert_positions(node: SimNode) -> tuple[bool, bool]:
    """(dispatch inside, combine inside) for a supernode containing expert compute."""
    members = member_dicts(node)
    if not members:
        return False, False
    idx = [i for i, m in enumerate(members) if m.get("op_type") in _EXPERT_OPS]
    a2a = [
        i
        for i, m in enumerate(members)
        if m.get("op_type") == "collective"
        and m.get("attributes", {}).get("collective_kind") == "all_to_all"
    ]
    if not idx:
        return False, False
    return any(i < idx[0] for i in a2a), any(i > idx[-1] for i in a2a)


def _insert_ep(graph: SimGraph, degrees: Mapping[str, int], pass_name: str) -> None:
    for node in list(graph.nodes):
        if not _has_ops(node, _EXPERT_OPS):
            continue
        inner_dispatch, inner_combine = _expert_positions(node)
        nodes = node_map(graph)
        in_edges = _data_in_edges(graph, node.node_id)
        if not inner_dispatch and not any(
            _producer_is(nodes[e.src], "all_to_all", e.tensor_name) for e in in_edges
        ):
            candidates = [
                e for e in in_edges if not _has_ops(nodes[e.src], frozenset({"moe_router"}))
            ]
            if candidates:
                _splice(
                    graph, candidates[0], "all_to_all", "ep", "ep_dispatch", node.layer_group_id,
                    degrees, pass_name, {"phase": "dispatch"}, only_edge_dst=True,
                )
        nodes = node_map(graph)
        out_edges = _data_out_edges(graph, node.node_id)
        if not inner_combine and out_edges and not any(
            _consumer_is(nodes[e.dst], "all_to_all", e.tensor_name) for e in out_edges
        ):
            _splice(
                graph, out_edges[0], "all_to_all", "ep", "ep_combine", node.layer_group_id,
                degrees, pass_name, {"phase": "combine"},
            )


def _insert_cp(graph: SimGraph, degrees: Mapping[str, int], pass_name: str) -> None:
    for node in list(graph.nodes):
        if not _has_ops(node, frozenset({"attention"})):
            continue
        nodes = node_map(graph)
        in_edges = _data_in_edges(graph, node.node_id)
        if not in_edges or any(_producer_is(nodes[e.src], "all_gather", e.tensor_name) for e in in_edges):
            continue
        _splice(graph, in_edges[0], "all_gather", "cp", "cp_all_gather", node.layer_group_id, degrees, pass_name)


def _insert_pp(graph: SimGraph, degrees: Mapping[str, int], pass_name: str) -> None:
    done: set[tuple[str | None, str | None]] = set()
    for edge in list(graph.edges):
        if edge.edge_kind not in DATA_EDGE_KINDS:
            continue
        nodes = node_map(graph)
        src, dst = nodes[edge.src], nodes[edge.dst]
        if src.layer_group_id is None or src.layer_group_id == dst.layer_group_id:
            continue
        if is_collective(src, "p2p") or is_collective(dst, "p2p"):
            continue
        if dst.op_type is OpType.KV_TRANSFER:
            continue
        if not (_phase_side(graph, src) & _phase_side(graph, dst)):
            continue  # prefill -> decode hand-off is a kv_transfer, not a PP stage boundary
        boundary = (src.layer_group_id, dst.layer_group_id)
        if boundary in done:
            continue
        done.add(boundary)
        _splice(
            graph, edge, "p2p", "pp", "pp_p2p", None, degrees, pass_name,
            {"count": degrees["pp"] - 1},
        )


def _phase_side(graph: SimGraph, node: SimNode) -> set[str]:
    if node.layer_group_id is None:
        return {"prefill", "decode"}
    group = graph.get_layer_group_map().get(node.layer_group_id)
    return set(group.active_in_phases) if group else {"prefill", "decode"}


def _pd_roles(deployment: Mapping[str, Any]) -> tuple[str, str]:
    names = list(deployment.get("roles", {}))
    src = "prefill" if "prefill" in names else names[0]
    dst = "decode" if "decode" in names else names[-1]
    return src, dst


def _declares_kv_cache(node: SimNode) -> bool:
    """True if ``node`` (or, for a fused supernode, a member attention) declares a KV cache."""
    members = member_dicts(node)
    if members:
        return any(
            m.get("op_type") == "attention" and kv_cache_inputs(SimNode.from_dict(m))
            for m in members
        )
    return node.op_type is OpType.ATTENTION and bool(kv_cache_inputs(node))


def _kv_source_nodes(graph: SimGraph) -> list[SimNode]:
    """Prefill-side attention nodes whose KV cache the P->D transfer carries.

    Candidates are restricted to attention nodes that declare a KV cache
    (:func:`roofsim.ir.kv_cache.kv_cache_inputs`) so a cache-less prefill-only
    attention (e.g. a vision encoder) cannot hijack the choice; when no
    attention declares a cache every attention is a candidate.  Within the
    candidates prefill-only attention is preferred (an encoder whose cache the
    decoder reuses), else any attention active in prefill.
    """
    attn = [n for n in graph.nodes if _has_ops(n, frozenset({"attention"}))]
    attn = [n for n in attn if _declares_kv_cache(n)] or attn
    prefill_only = [n for n in attn if _phase_side(graph, n) == {"prefill"}]
    return prefill_only or [n for n in attn if "prefill" in _phase_side(graph, n)]


def _ensure_kv_transfer(graph: SimGraph, deployment: Mapping[str, Any], pass_name: str) -> None:
    kv_cache = deployment.get("kv_cache") or {}
    pd = kv_cache.get("pd_transfer") or {}
    src_role, dst_role = _pd_roles(deployment)
    annotation = {
        "src_role": src_role,
        "dst_role": dst_role,
        "layerwise_async": bool(pd.get("layerwise_async", False)),
        "kv_dtype": kv_cache.get("dtype"),
    }
    existing = [n for n in graph.nodes if n.op_type is OpType.KV_TRANSFER]
    existing += [n for n in graph.nodes if "kv_transfer" in member_op_types(n) and n not in existing]
    if existing:
        for node in existing:
            node.attributes.update(annotation)
            for m in member_dicts(node):
                if m.get("op_type") == "kv_transfer":
                    m.setdefault("attributes", {}).update(annotation)
        return
    sources = _kv_source_nodes(graph)
    if not sources:
        return
    groups = graph.get_layer_group_map()
    kv_layers = sum(groups[n.layer_group_id].repeat if n.layer_group_id else 1 for n in sources)
    node = SimNode(
        node_id=unique_node_id(graph, "pd_kv_transfer"),
        op_type=OpType.KV_TRANSFER,
        name="pd_kv_transfer",
        attributes={
            **annotation,
            "fabric": pd.get("fabric", "auto"),
            "kv_source_nodes": [n.node_id for n in sources],
            "kv_layers": kv_layers,
        },
        execution={"sharding": {"inserted_by": pass_name}},
    )
    _wire_kv_transfer(graph, node, sources)


def _decode_only(graph: SimGraph, node: SimNode) -> bool:
    return "prefill" not in _phase_side(graph, node)


def _kv_payload_edges(graph: SimGraph, sources: list[SimNode]) -> list[SimEdge]:
    """Data edges carrying a tensor from a prefill-side attention to the decode side."""
    nodes = node_map(graph)
    src_ids = {n.node_id for n in sources}
    return [
        e
        for e in graph.edges
        if e.src in src_ids
        and e.edge_kind in DATA_EDGE_KINDS
        and e.tensor_name is not None
        and _decode_only(graph, nodes[e.dst])
        and _payload(nodes[e.src], nodes[e.dst], e.tensor_name) is not None
    ]


def _undelivered_inputs(graph: SimGraph, node: SimNode) -> list[TensorMeta]:
    delivered = {e.tensor_name for e in graph.edges if e.dst == node.node_id}
    return [t for t in node.inputs if t.name not in delivered]


def _wire_kv_transfer(graph: SimGraph, node: SimNode, sources: list[SimNode]) -> None:
    """Interpose ``node`` on every prefill-attention -> decode-side KV dependency.

    1. Existing data edges from a prefill-side attention to a decode-only consumer
       are rerouted through the transfer: the source tensor becomes a transfer
       input, a ``<name>__kv_transfer`` output (same shape/dtype) replaces the
       consumer's input.
    2. Otherwise (prefill and decode halves disconnected) decode-only attention
       nodes are linked through the transfer; an undelivered decode-attention
       input whose tensor name also appears on a prefill attention is treated as
       the KV payload, else the dependency is a pure control edge.
    """
    nodes = node_map(graph)
    payload_edges = _kv_payload_edges(graph, sources)
    renamed: dict[str, TensorMeta] = {}

    def _out_tensor(t: TensorMeta) -> TensorMeta:
        if t.name not in renamed:
            node.inputs.append(copy.deepcopy(t))
            renamed[t.name] = TensorMeta(
                name=f"{t.name}__kv_transfer",
                shape=list(t.shape),
                dtype=t.dtype,
                quant_recipe=t.quant_recipe,
                bytes_per_elem=t.bytes_per_elem,
            )
            node.outputs.append(renamed[t.name])
        return renamed[t.name]

    new_edges: list[SimEdge] = []
    seen: set[tuple[str, str, str, str | None]] = set()

    def _add(edge: SimEdge) -> None:
        key = (edge.src, edge.dst, edge.edge_kind, edge.tensor_name)
        if key not in seen:
            seen.add(key)
            new_edges.append(edge)

    if payload_edges:
        reroute = {id(e) for e in payload_edges}
        kept = [e for e in graph.edges if id(e) not in reroute]
        for e in payload_edges:
            src, dst = nodes[e.src], nodes[e.dst]
            payload = _payload(src, dst, e.tensor_name)
            assert payload is not None and e.tensor_name is not None
            out = _out_tensor(payload)
            _add(SimEdge(e.src, node.node_id, e.edge_kind, e.tensor_name))
            _add(SimEdge(node.node_id, e.dst, e.edge_kind, out.name))
            dst.inputs = [
                TensorMeta(
                    name=out.name,
                    shape=list(t.shape),
                    dtype=t.dtype,
                    quant_recipe=t.quant_recipe,
                    bytes_per_elem=t.bytes_per_elem,
                )
                if t.name == e.tensor_name
                else t
                for t in dst.inputs
            ]
        graph.edges = kept + new_edges
        graph.nodes.append(node)
        return

    src_tensors = {t.name: (s, t) for s in sources for t in list(s.outputs) + list(s.inputs)}
    sinks = [
        n
        for n in graph.nodes
        if _has_ops(n, frozenset({"attention"})) and _decode_only(graph, n)
    ]
    for sink in sinks:
        matched = [t for t in _undelivered_inputs(graph, sink) if t.name in src_tensors]
        for t in matched:
            src, src_t = src_tensors[t.name]
            out = _out_tensor(src_t)
            _add(SimEdge(src.node_id, node.node_id, "tensor", t.name))
            _add(SimEdge(node.node_id, sink.node_id, "tensor", out.name))
            sink.inputs = [
                TensorMeta(
                    name=out.name,
                    shape=list(x.shape),
                    dtype=x.dtype,
                    quant_recipe=x.quant_recipe,
                    bytes_per_elem=x.bytes_per_elem,
                )
                if x.name == t.name
                else x
                for x in sink.inputs
            ]
        if not matched:
            _add(SimEdge(node.node_id, sink.node_id, "control"))
    for src in sources:
        if not any(e.src == src.node_id for e in new_edges):
            _add(SimEdge(src.node_id, node.node_id, "control"))
    graph.nodes.append(node)
    graph.edges.extend(new_edges)


# --------------------------------------------------------------------------- #
# The pass                                                                    #
# --------------------------------------------------------------------------- #
class ParallelismShardingPass(GraphPass):
    """Annotate per-rank sharding divisors and inject parallelism collectives.

    Context: ``deployment`` (required), ``role`` (required for multi-role
    deployments), ``topology`` (optional :class:`ClusterTopology` used to resolve
    ``node_bindings``).
    """

    name = "parallelism_sharding_pass"

    def run(self, graph: SimGraph, context: dict[str, Any]) -> SimGraph:
        deployment = context.get("deployment")
        if not isinstance(deployment, Mapping):
            raise ValueError("ParallelismShardingPass requires context['deployment']")
        role, _cfg, degrees, _ = validate_deployment_role(
            deployment, context.get("role"), context.get("topology")
        )
        out = clone_graph(graph)
        if degrees["tp"] > 1:
            _insert_tp(out, degrees, self.name)
        if degrees["ep"] > 1:
            _insert_ep(out, degrees, self.name)
        if degrees["cp"] > 1:
            _insert_cp(out, degrees, self.name)
        if degrees["pp"] > 1:
            _insert_pp(out, degrees, self.name)
        if deployment.get("mode") == "pd_disaggregated":
            _ensure_kv_transfer(out, deployment, self.name)
        for node in out.nodes:
            annotate_node(node, role, degrees, out)
        errors = out.validate()
        if errors:  # pragma: no cover - defensive
            raise ValueError(f"ParallelismShardingPass produced an invalid graph: {errors}")
        return out


__all__ = [
    "DEFAULT_COLLECTIVE_AXIS",
    "PARALLEL_AXES",
    "SHARDING_RULES",
    "ParallelismShardingPass",
    "expert_divisor",
    "expected_world_size",
    "parallel_degrees",
    "per_rank_divisors",
    "resolve_role",
    "validate_deployment_role",
]
