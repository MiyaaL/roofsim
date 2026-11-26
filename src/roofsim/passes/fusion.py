"""Runtime fusion presets, custom fusion groups and ``graph_patch.json`` (Milestone M1-03).

Fusion rules are **data-driven structural patterns** (op types + attribute
predicates + adjacency); no model names, node names or dimensions are consulted.
Rules are bundled into named :class:`FusionPreset` objects held in a registry that
users may extend with :func:`register_fusion_preset`.

Fused node contract (consumed by the cost model)::

    op_type                       = fused_supernode
    node_id                       = group_id
    attributes["fusion_kind"]     in {compute_hbm, comm_compute, prefetch}
    attributes["members"]         = [SimNode.to_dict() ...]  (topological order, lossless)
    attributes["internal_edges"]  = removed member<->member edges (SimEdge dicts)
    execution["fusion_group_id"]  = group_id
    execution["comm_sm_fraction"] copied when given
    inputs / outputs              = only tensors crossing the group boundary
    weights                       = concatenation of member weights

Additional bookkeeping keys (``boundary_edges``, ``restore_index``,
``fusion_ordinal``, ``fusion_source``) make :func:`unfuse_group` restore the
original member nodes and edges exactly.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from roofsim.ir.simgraph import OpType, SimEdge, SimGraph, SimNode
from roofsim.passes._graph import (
    clone_graph,
    edge_key,
    node_map,
    op_value,
    predecessors,
    reachable,
    successors,
)
from roofsim.passes.base import GraphPass

FUSION_KINDS: frozenset[str] = frozenset({"compute_hbm", "comm_compute", "prefetch"})
GRAPH_PATCH_SCHEMA_VERSION = "0.1"
MAX_COMM_SM_FRACTION = 0.95


def _check_fusion_kind(kind: Any, where: str) -> None:
    if kind not in FUSION_KINDS:
        raise ValueError(
            f"Invalid fusion_kind {kind!r} for {where}; expected one of {sorted(FUSION_KINDS)}"
        )


# --------------------------------------------------------------------------- #
# Structural pattern primitives                                               #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class NodePattern:
    """Match a node by op type and (optional) exact attribute values."""

    op_types: frozenset[str]
    attrs: tuple[tuple[str, Any], ...] = ()

    @classmethod
    def of(cls, *op_types: str | OpType, **attrs: Any) -> NodePattern:
        names = frozenset(t.value if isinstance(t, OpType) else str(t) for t in op_types)
        unknown = names - {t.value for t in OpType}
        if unknown:
            raise ValueError(f"NodePattern references unknown op types: {sorted(unknown)}")
        return cls(op_types=names, attrs=tuple(sorted(attrs.items())))

    def matches(self, node: SimNode) -> bool:
        if op_value(node) not in self.op_types:
            return False
        return all(node.attributes.get(key) == value for key, value in self.attrs)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"op_types": sorted(self.op_types)}
        if self.attrs:
            out["attrs"] = dict(self.attrs)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> NodePattern:
        return cls.of(*data["op_types"], **dict(data.get("attrs", {})))


@dataclass(frozen=True)
class NeighborPattern:
    """A neighbour of a :class:`StarRule` anchor.

    ``direction`` is ``"pred"`` or ``"succ"``.  ``exclusive`` requires the
    neighbour to connect to nothing else on the anchor side (its only successor
    for ``pred``, its only predecessor for ``succ``).  Optional neighbours are
    absorbed when present but do not block the match when absent.
    """

    direction: str
    pattern: NodePattern
    required: bool = True
    exclusive: bool = False

    def __post_init__(self) -> None:
        if self.direction not in ("pred", "succ"):
            raise ValueError(f"NeighborPattern.direction must be 'pred' or 'succ', got {self.direction!r}")


class FusionRule:
    """Base class: propose candidate member lists for fusion."""

    # Concrete rules are frozen dataclasses declaring ``name`` and ``fusion_kind``
    # fields; no class-level defaults here (they would leak into dataclass fields).
    name: str
    fusion_kind: str

    def candidates(self, graph: SimGraph) -> Iterable[list[str]]:  # pragma: no cover - abstract
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:  # pragma: no cover - abstract
        raise NotImplementedError


@dataclass(frozen=True)
class ChainRule(FusionRule):
    """Fold a single-consumer epilogue chain into its producing anchor.

    Starting at each ``anchor`` node, repeatedly absorb the tail's only consumer
    while it matches ``absorb``, lives in the same layer group and reads only
    tensors produced inside the group (so multi-input ops such as residual adds,
    whose second operand arrives from outside, terminate the chain).
    """

    name: str
    anchor: NodePattern
    absorb: NodePattern
    fusion_kind: str = "compute_hbm"

    def candidates(self, graph: SimGraph) -> Iterable[list[str]]:
        succ = successors(graph)
        preds = predecessors(graph)
        nodes = node_map(graph)
        for node in graph.topological_order():
            if not self.anchor.matches(node):
                continue
            members = [node.node_id]
            produced = {t.name for t in node.outputs}
            tail = node.node_id
            while len(succ[tail]) == 1:
                nxt = nodes[succ[tail][0]]
                if not self.absorb.matches(nxt) or nxt.layer_group_id != node.layer_group_id:
                    break
                if preds[nxt.node_id] != [tail]:
                    break
                if not nxt.inputs or any(t.name not in produced for t in nxt.inputs):
                    break
                members.append(nxt.node_id)
                produced.update(t.name for t in nxt.outputs)
                tail = nxt.node_id
            if len(members) > 1:
                yield members

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "chain",
            "name": self.name,
            "anchor": self.anchor.to_dict(),
            "absorb": self.absorb.to_dict(),
            "fusion_kind": self.fusion_kind,
        }


@dataclass(frozen=True)
class SiblingRule(FusionRule):
    """Fuse sibling ops sharing one input tensor and all feeding the same consumer.

    The canonical instance is QKV fusion: separate Q/K/V ``gemm`` projections of
    the same normalised hidden state feeding one ``attention`` node.
    """

    name: str
    member: NodePattern
    consumer: NodePattern
    min_members: int = 2
    fusion_kind: str = "compute_hbm"

    def candidates(self, graph: SimGraph) -> Iterable[list[str]]:
        succ = successors(graph)
        preds = predecessors(graph)
        nodes = node_map(graph)
        for consumer in graph.topological_order():
            if not self.consumer.matches(consumer):
                continue
            by_input: dict[str, list[str]] = {}
            for pid in preds[consumer.node_id]:
                sibling = nodes[pid]
                if not self.member.matches(sibling) or succ[pid] != [consumer.node_id]:
                    continue
                if not sibling.inputs or sibling.layer_group_id != consumer.layer_group_id:
                    continue
                by_input.setdefault(sibling.inputs[0].name, []).append(pid)
            for members in by_input.values():
                if len(members) >= self.min_members:
                    yield members

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "siblings",
            "name": self.name,
            "member": self.member.to_dict(),
            "consumer": self.consumer.to_dict(),
            "min_members": self.min_members,
            "fusion_kind": self.fusion_kind,
        }


@dataclass(frozen=True)
class StarRule(FusionRule):
    """Fuse an anchor with matching predecessor / successor neighbours."""

    name: str
    anchor: NodePattern
    neighbors: tuple[NeighborPattern, ...] = field(default_factory=tuple)
    fusion_kind: str = "comm_compute"

    def candidates(self, graph: SimGraph) -> Iterable[list[str]]:
        succ = successors(graph)
        preds = predecessors(graph)
        nodes = node_map(graph)
        for node in graph.topological_order():
            if not self.anchor.matches(node):
                continue
            members = [node.node_id]
            ok = True
            for spec in self.neighbors:
                pool = preds[node.node_id] if spec.direction == "pred" else succ[node.node_id]
                found = None
                for nid in pool:
                    cand = nodes[nid]
                    if nid in members or not spec.pattern.matches(cand):
                        continue
                    if cand.layer_group_id != node.layer_group_id:
                        continue
                    if spec.exclusive:
                        back = succ[nid] if spec.direction == "pred" else preds[nid]
                        if back != [node.node_id]:
                            continue
                    found = nid
                    break
                if found is None:
                    if spec.required:
                        ok = False
                        break
                    continue
                members.append(found)
            if ok and len(members) > 1:
                yield members

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "star",
            "name": self.name,
            "anchor": self.anchor.to_dict(),
            "neighbors": [
                {
                    "direction": n.direction,
                    "pattern": n.pattern.to_dict(),
                    "required": n.required,
                    "exclusive": n.exclusive,
                }
                for n in self.neighbors
            ],
            "fusion_kind": self.fusion_kind,
        }


def rule_from_dict(data: Mapping[str, Any]) -> FusionRule:
    """Build a :class:`FusionRule` from its JSON-friendly dict form."""
    kind = data.get("kind")
    fusion_kind = str(data.get("fusion_kind", "compute_hbm"))
    _check_fusion_kind(fusion_kind, f"rule {data.get('name')!r}")
    if kind == "chain":
        return ChainRule(
            name=str(data["name"]),
            anchor=NodePattern.from_dict(data["anchor"]),
            absorb=NodePattern.from_dict(data["absorb"]),
            fusion_kind=fusion_kind,
        )
    if kind == "siblings":
        return SiblingRule(
            name=str(data["name"]),
            member=NodePattern.from_dict(data["member"]),
            consumer=NodePattern.from_dict(data["consumer"]),
            min_members=int(data.get("min_members", 2)),
            fusion_kind=fusion_kind,
        )
    if kind == "star":
        return StarRule(
            name=str(data["name"]),
            anchor=NodePattern.from_dict(data["anchor"]),
            neighbors=tuple(
                NeighborPattern(
                    direction=str(n["direction"]),
                    pattern=NodePattern.from_dict(n["pattern"]),
                    required=bool(n.get("required", True)),
                    exclusive=bool(n.get("exclusive", False)),
                )
                for n in data.get("neighbors", [])
            ),
            fusion_kind=fusion_kind,
        )
    raise ValueError(f"Unknown fusion rule kind {kind!r}; expected chain | siblings | star")


# --------------------------------------------------------------------------- #
# Presets & registry                                                          #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FusionPreset:
    name: str
    rules: tuple[FusionRule, ...] = ()
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "rules": [rule.to_dict() for rule in self.rules],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FusionPreset:
        return cls(
            name=str(data["name"]),
            rules=tuple(rule_from_dict(r) for r in data.get("rules", [])),
            description=str(data.get("description", "")),
        )


_GEMM_LIKE = NodePattern.of(OpType.GEMM, OpType.GROUPED_GEMM)
_EPILOGUE = NodePattern.of(OpType.NORM, OpType.ACTIVATION, OpType.ELEMENTWISE)
_ALL_TO_ALL = NodePattern.of(OpType.COLLECTIVE, collective_kind="all_to_all")

#: Generic rule (a): gemm epilogue fusion of norm / activation / elementwise chains.
EPILOGUE_RULE = ChainRule(name="epilogue", anchor=_GEMM_LIKE, absorb=_EPILOGUE)
#: Generic rule (b): QKV sibling-projection fusion.
QKV_RULE = SiblingRule(
    name="qkv",
    member=NodePattern.of(OpType.GEMM),
    consumer=NodePattern.of(OpType.ATTENTION),
)
#: MegaMoE: router + dispatch + expert compute + combine as one comm/compute kernel.
MEGAMOE_RULE = StarRule(
    name="megamoe",
    anchor=NodePattern.of(OpType.GROUPED_GEMM, OpType.MOE_FUSED),
    neighbors=(
        NeighborPattern("pred", NodePattern.of(OpType.MOE_ROUTER), required=True),
        NeighborPattern("pred", _ALL_TO_ALL, required=False, exclusive=True),
        NeighborPattern("succ", _ALL_TO_ALL, required=False, exclusive=True),
    ),
    fusion_kind="comm_compute",
)

_GENERIC_RULES: tuple[FusionRule, ...] = (QKV_RULE, EPILOGUE_RULE)

_PRESETS: dict[str, FusionPreset] = {}


def register_fusion_preset(preset: FusionPreset, *, overwrite: bool = False) -> FusionPreset:
    """Register ``preset`` (``ValueError`` on duplicate name unless ``overwrite``)."""
    if not isinstance(preset, FusionPreset):
        raise TypeError(f"Expected FusionPreset, got {type(preset).__name__}")
    if not preset.name:
        raise ValueError("FusionPreset.name must be non-empty")
    if preset.name in _PRESETS and not overwrite:
        raise ValueError(f"Fusion preset {preset.name!r} is already registered")
    for rule in preset.rules:
        _check_fusion_kind(rule.fusion_kind, f"rule {rule.name!r}")
    _PRESETS[preset.name] = preset
    return preset


def unregister_fusion_preset(name: str) -> None:
    _PRESETS.pop(name, None)


def list_fusion_presets() -> list[str]:
    return sorted(_PRESETS)


def get_fusion_preset(name: str) -> FusionPreset:
    try:
        return _PRESETS[name]
    except KeyError:
        raise ValueError(
            f"Unknown fusion preset {name!r}; known presets: {', '.join(list_fusion_presets())}"
        ) from None


register_fusion_preset(FusionPreset("none", (), "Identity: no fusion."))
register_fusion_preset(
    FusionPreset("vllm_default", _GENERIC_RULES, "Generic QKV + gemm epilogue fusion.")
)
register_fusion_preset(
    FusionPreset(
        "deepep_unfused",
        _GENERIC_RULES,
        "Generic rules; MoE dispatch/combine collectives remain separate nodes.",
    )
)
register_fusion_preset(
    FusionPreset(
        "sglang_megamoe",
        (MEGAMOE_RULE, *_GENERIC_RULES),
        "Generic rules plus router/dispatch/expert/combine comm-compute supernode.",
    )
)


# --------------------------------------------------------------------------- #
# Fuse / unfuse primitives                                                    #
# --------------------------------------------------------------------------- #
def _nested_member_ids(node_dict: Mapping[str, Any]) -> set[str]:
    out: set[str] = set()
    for member in node_dict.get("attributes", {}).get("members", []) or []:
        out.add(str(member["node_id"]))
        out |= _nested_member_ids(member)
    return out


def _container_of(graph: SimGraph, node_id: str) -> str | None:
    """Top-level supernode id containing ``node_id`` (at any nesting depth)."""
    for node in graph.nodes:
        if node.op_type is OpType.FUSED_SUPERNODE and node_id in _nested_member_ids(node.to_dict()):
            return node.node_id
    return None


def _max_ordinal(graph: SimGraph) -> int:
    best = 0
    for node in graph.nodes:
        if node.op_type is OpType.FUSED_SUPERNODE:
            best = max(best, int(node.attributes.get("fusion_ordinal", 0) or 0))
    return best


def check_fusible(graph: SimGraph, member_ids: list[str], group_id: str) -> None:
    """Raise ``ValueError`` unless ``member_ids`` form a valid fusion group."""
    if not member_ids:
        raise ValueError(f"Fusion group {group_id!r} has no members")
    if len(set(member_ids)) != len(member_ids):
        raise ValueError(f"Fusion group {group_id!r} lists a member more than once")
    nodes = node_map(graph)
    unknown = [m for m in member_ids if m not in nodes]
    if unknown:
        hints = []
        for m in unknown:
            container = _container_of(graph, m)
            hints.append(f"{m} (already fused into {container})" if container else m)
        raise ValueError(f"Fusion group {group_id!r} references unknown node ids: {', '.join(hints)}")
    groups = {nodes[m].layer_group_id for m in member_ids}
    if len(groups) > 1:
        raise ValueError(
            f"Fusion group {group_id!r} spans multiple layer groups {sorted(map(str, groups))}; "
            "a fusion group must live entirely inside one layer_group_id (or be ungrouped)"
        )
    if group_id in nodes and group_id not in member_ids:
        raise ValueError(f"Fusion group id {group_id!r} collides with an existing node id")
    # Convexity: no path leaving the group may re-enter it (would create a cycle).
    member_set = set(member_ids)
    succ = successors(graph)
    frontier = [d for m in member_ids for d in succ[m] if d not in member_set]
    if reachable(frontier, succ) & member_set:
        raise ValueError(
            f"Fusion group {group_id!r} is not convex: a path leaves and re-enters the group, "
            "so fusing it would create a cycle"
        )


def fuse_group(
    graph: SimGraph,
    group_id: str,
    member_ids: list[str],
    *,
    fusion_kind: str = "compute_hbm",
    comm_sm_fraction: float | None = None,
    source: str = "custom",
) -> SimGraph:
    """Return a new graph with ``member_ids`` collapsed into one ``fused_supernode``."""
    out = clone_graph(graph)
    _fuse_in_place(out, group_id, list(member_ids), fusion_kind, comm_sm_fraction, source)
    return out


def _fuse_in_place(
    graph: SimGraph,
    group_id: str,
    member_ids: list[str],
    fusion_kind: str,
    comm_sm_fraction: float | None,
    source: str,
) -> None:
    _check_fusion_kind(fusion_kind, f"fusion group {group_id!r}")
    if comm_sm_fraction is not None:
        if isinstance(comm_sm_fraction, bool) or not isinstance(comm_sm_fraction, (int, float)):
            raise ValueError(f"comm_sm_fraction for {group_id!r} must be a number")
        if not 0.0 <= float(comm_sm_fraction) <= MAX_COMM_SM_FRACTION:
            raise ValueError(
                f"comm_sm_fraction for {group_id!r} must be in [0, {MAX_COMM_SM_FRACTION}]"
            )
    check_fusible(graph, member_ids, group_id)

    member_set = set(member_ids)
    ordinal = _max_ordinal(graph) + 1
    node_index = {node.node_id: i for i, node in enumerate(graph.nodes)}
    topo_members = [n for n in graph.topological_order() if n.node_id in member_set]

    internal: list[tuple[int, SimEdge]] = []
    boundary: list[tuple[int, SimEdge]] = []
    for i, edge in enumerate(graph.edges):
        src_in, dst_in = edge.src in member_set, edge.dst in member_set
        if src_in and dst_in:
            internal.append((i, edge))
        elif src_in or dst_in:
            boundary.append((i, edge))

    produced = {t.name for m in topo_members for t in m.outputs}
    consumed = {t.name for m in topo_members for t in m.inputs}
    external_out = {e.tensor_name for _, e in boundary if e.src in member_set}
    inputs, outputs, seen_in, seen_out = [], [], set(), set()
    for member in topo_members:
        for t in member.inputs:
            if t.name not in produced and t.name not in seen_in:
                seen_in.add(t.name)
                inputs.append(copy.deepcopy(t))
        for t in member.outputs:
            if (t.name in external_out or t.name not in consumed) and t.name not in seen_out:
                seen_out.add(t.name)
                outputs.append(copy.deepcopy(t))
    weights = [copy.deepcopy(t) for m in topo_members for t in m.weights]

    execution: dict[str, Any] = {"fusion_group_id": group_id}
    if comm_sm_fraction is not None:
        execution["comm_sm_fraction"] = float(comm_sm_fraction)
    supernode = SimNode(
        node_id=group_id,
        op_type=OpType.FUSED_SUPERNODE,
        inputs=inputs,
        weights=weights,
        outputs=outputs,
        name=group_id,
        layer_group_id=topo_members[0].layer_group_id,
        compute_dtype=topo_members[0].compute_dtype,
        attributes={
            "fusion_kind": fusion_kind,
            "fusion_source": source,
            "fusion_ordinal": ordinal,
            "members": [m.to_dict() for m in topo_members],
            "internal_edges": [e.to_dict() for _, e in internal],
            "boundary_edges": [e.to_dict() for _, e in boundary],
            "restore_index": {
                "nodes": [node_index[m.node_id] for m in topo_members],
                "internal_edges": [i for i, _ in internal],
                "boundary_edges": [i for i, _ in boundary],
            },
        },
        execution=execution,
    )

    new_nodes: list[SimNode] = []
    placed = False
    for node in graph.nodes:
        if node.node_id in member_set:
            if not placed:
                new_nodes.append(supernode)
                placed = True
            continue
        new_nodes.append(node)
    graph.nodes = new_nodes

    new_edges: list[SimEdge] = []
    seen: set[tuple[str, str, str, str | None]] = set()
    for edge in graph.edges:
        src_in, dst_in = edge.src in member_set, edge.dst in member_set
        if src_in and dst_in:
            continue
        if src_in or dst_in:
            edge = SimEdge(
                src=group_id if src_in else edge.src,
                dst=group_id if dst_in else edge.dst,
                edge_kind=edge.edge_kind,
                tensor_name=edge.tensor_name,
            )
        key = edge_key(edge)
        if key in seen:
            continue
        seen.add(key)
        new_edges.append(edge)
    graph.edges = new_edges


def unfuse_group(graph: SimGraph, group_id: str) -> SimGraph:
    """Return a new graph with supernode ``group_id`` expanded back into its members."""
    out = clone_graph(graph)
    _unfuse_in_place(out, group_id)
    return out


def _unfuse_in_place(graph: SimGraph, group_id: str) -> None:
    nodes = node_map(graph)
    supernode = nodes.get(group_id)
    if supernode is None:
        container = _container_of(graph, group_id)
        where = f" (it is nested inside {container})" if container else ""
        raise ValueError(f"Cannot unfuse unknown fusion group {group_id!r}{where}")
    if supernode.op_type is not OpType.FUSED_SUPERNODE or not isinstance(
        supernode.attributes.get("members"), list
    ):
        raise ValueError(f"Node {group_id!r} is not a fused_supernode; nothing to unfuse")

    attrs = supernode.attributes
    members = [SimNode.from_dict(copy.deepcopy(m)) for m in attrs["members"]]
    member_ids = {m.node_id for m in members}
    clash = sorted(member_ids & (set(nodes) - {group_id}))
    if clash:
        raise ValueError(f"Cannot unfuse {group_id!r}: member ids already present: {clash}")
    restore = attrs.get("restore_index", {})
    node_pos = list(restore.get("nodes", [len(graph.nodes)] * len(members)))
    internal = [SimEdge.from_dict(e) for e in attrs.get("internal_edges", [])]
    boundary = [SimEdge.from_dict(e) for e in attrs.get("boundary_edges", [])]
    internal_pos = list(restore.get("internal_edges", [len(graph.edges)] * len(internal)))
    boundary_pos = list(restore.get("boundary_edges", [len(graph.edges)] * len(boundary)))
    if not boundary and not attrs.get("boundary_edges"):
        # Supernode created without boundary bookkeeping: rebuild from current edges.
        boundary = _derive_boundary_edges(graph, supernode, members)
        boundary_pos = [len(graph.edges)] * len(boundary)

    live_ids = set(nodes) - {group_id}

    def resolve(endpoint: str) -> str:
        if endpoint in member_ids or endpoint in live_ids:
            return endpoint
        container = _container_of(graph, endpoint)
        if container is None or container == group_id:
            raise ValueError(
                f"Cannot unfuse {group_id!r}: boundary endpoint {endpoint!r} no longer exists"
            )
        return container

    # 1) drop the supernode and its edges
    graph.nodes = [n for n in graph.nodes if n.node_id != group_id]
    graph.edges = [e for e in graph.edges if e.src != group_id and e.dst != group_id]

    # 2) re-insert members at their original positions
    for pos, member in sorted(zip(node_pos, members, strict=False), key=lambda p: p[0]):
        graph.nodes.insert(min(pos, len(graph.nodes)), member)

    # 3) re-insert internal + boundary edges at their original positions
    restored: list[tuple[int, SimEdge]] = list(zip(internal_pos, internal, strict=False))
    for pos, edge in zip(boundary_pos, boundary, strict=False):
        restored.append(
            (pos, SimEdge(resolve(edge.src), resolve(edge.dst), edge.edge_kind, edge.tensor_name))
        )
    existing = {edge_key(e) for e in graph.edges}
    for pos, edge in sorted(restored, key=lambda p: p[0]):
        key = edge_key(edge)
        if key in existing:
            continue
        existing.add(key)
        graph.edges.insert(min(pos, len(graph.edges)), edge)

    # 4) other supernodes that recorded ``group_id`` as a boundary endpoint now
    #    point at the restored member that actually produced / consumed the edge.
    for other in graph.nodes:
        if other.op_type is not OpType.FUSED_SUPERNODE:
            continue
        rec = other.attributes.get("boundary_edges")
        if not isinstance(rec, list) or not any(
            e.get("src") == group_id or e.get("dst") == group_id for e in rec
        ):
            continue
        positions = list(other.attributes.get("restore_index", {}).get("boundary_edges", []))
        new_rec: list[dict[str, Any]] = []
        new_pos: list[int] = []
        for idx, e in enumerate(rec):
            pos = positions[idx] if idx < len(positions) else len(graph.edges)
            if e.get("src") != group_id and e.get("dst") != group_id:
                new_rec.append(e)
                new_pos.append(pos)
                continue
            for repl in _expand_endpoint(e, group_id, boundary, members):
                new_rec.append(repl)
                new_pos.append(pos)
        other.attributes["boundary_edges"] = new_rec
        other.attributes.setdefault("restore_index", {})["boundary_edges"] = new_pos


def _expand_endpoint(
    rec: Mapping[str, Any],
    group_id: str,
    boundary: list[SimEdge],
    members: list[SimNode],
) -> list[dict[str, Any]]:
    """Map a recorded edge touching ``group_id`` onto the original member edge(s)."""
    member_ids = {m.node_id for m in members}
    is_src = rec.get("src") == group_id
    other_end = rec.get("dst") if is_src else rec.get("src")
    matches = []
    for b in boundary:
        if b.edge_kind != rec.get("edge_kind", "tensor") or b.tensor_name != rec.get("tensor_name"):
            continue
        if is_src and b.src in member_ids and b.dst == other_end:
            matches.append(b.to_dict())
        elif not is_src and b.dst in member_ids and b.src == other_end:
            matches.append(b.to_dict())
    if matches:
        return matches
    tensor = rec.get("tensor_name")
    chosen = None
    for m in members:
        names = {t.name for t in (m.outputs if is_src else m.inputs)}
        if tensor is not None and tensor in names:
            chosen = m.node_id
            break
    if chosen is None:
        chosen = members[-1].node_id if is_src else members[0].node_id
    out = dict(rec)
    out["src" if is_src else "dst"] = chosen
    return [out]


def _derive_boundary_edges(
    graph: SimGraph, supernode: SimNode, members: list[SimNode]
) -> list[SimEdge]:
    out: list[SimEdge] = []
    for edge in graph.edges:
        if edge.src == supernode.node_id:
            rec = {"src": edge.src, "dst": edge.dst, "edge_kind": edge.edge_kind, "tensor_name": edge.tensor_name}
            out.extend(SimEdge.from_dict(d) for d in _expand_endpoint(rec, supernode.node_id, [], members))
        elif edge.dst == supernode.node_id:
            rec = {"src": edge.src, "dst": edge.dst, "edge_kind": edge.edge_kind, "tensor_name": edge.tensor_name}
            out.extend(SimEdge.from_dict(d) for d in _expand_endpoint(rec, supernode.node_id, [], members))
    return out


def count_members(graph: SimGraph) -> int:
    """Total number of original (leaf) nodes represented by ``graph``."""

    def leaves(d: Mapping[str, Any]) -> int:
        members = d.get("attributes", {}).get("members") if d.get("op_type") == "fused_supernode" else None
        if not members:
            return 1
        return sum(leaves(m) for m in members)

    return sum(leaves(n.to_dict()) for n in graph.nodes)


# --------------------------------------------------------------------------- #
# Preset application                                                          #
# --------------------------------------------------------------------------- #
def _group_id_for(graph: SimGraph, anchor: str, rule_name: str) -> str:
    base = f"{anchor}__{rule_name}"
    existing = {n.node_id for n in graph.nodes}
    if base not in existing:
        return base
    index = 1
    while f"{base}_{index}" in existing:
        index += 1
    return f"{base}_{index}"


def apply_preset(
    graph: SimGraph,
    preset: FusionPreset | str,
    *,
    skip_group_ids: Iterable[str] = (),
    skipped: set[str] | None = None,
) -> SimGraph:
    """Return a new graph with ``preset`` applied to a fixpoint (hence idempotent).

    Matches whose deterministic group id (``<first member>__<rule name>``) is in
    ``skip_group_ids`` are left unfused; their ids are added to ``skipped``.  This
    is how ``graph_patch.unfuse`` suppresses a preset group stably across reruns.
    """
    if isinstance(preset, str):
        preset = get_fusion_preset(preset)
    skip = set(skip_group_ids)
    out = clone_graph(graph)
    blocked: set[tuple[str, ...]] = set()
    changed = True
    while changed:
        changed = False
        for rule in preset.rules:
            for members in list(rule.candidates(out)):
                key = (rule.name, *members)
                if key in blocked:
                    continue
                live = {n.node_id for n in out.nodes}
                if not all(m in live for m in members):
                    continue  # consumed by an earlier candidate in this sweep
                group_id = _group_id_for(out, members[0], rule.name)
                if group_id in skip:
                    blocked.add(key)
                    if skipped is not None:
                        skipped.add(group_id)
                    continue
                try:
                    check_fusible(out, members, group_id)
                except ValueError:
                    blocked.add(key)
                    continue  # presets are best-effort; invalid matches are skipped
                _fuse_in_place(
                    out, group_id, members, rule.fusion_kind, None, f"preset_rule:{rule.name}"
                )
                changed = True
    return out


def unfuse_all(graph: SimGraph) -> SimGraph:
    """Return ``graph`` with every ``fused_supernode`` expanded (most recent first)."""
    out = clone_graph(graph)
    while True:
        supers = [n for n in out.nodes if n.op_type is OpType.FUSED_SUPERNODE]
        if not supers:
            return out
        last = max(supers, key=lambda n: int(n.attributes.get("fusion_ordinal", 0) or 0))
        _unfuse_in_place(out, last.node_id)


def preset_group_ids(graph: SimGraph, preset: FusionPreset | str) -> set[str]:
    """Supernode ids ``preset`` creates on ``graph``."""
    out = apply_preset(graph, preset)
    return {n.node_id for n in out.nodes if n.op_type is OpType.FUSED_SUPERNODE} - {
        n.node_id for n in graph.nodes
    }


# --------------------------------------------------------------------------- #
# graph_patch.json / custom fusion groups                                     #
# --------------------------------------------------------------------------- #
def load_graph_patch(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    validate_graph_patch(data)
    return data


def _validate_group_item(item: Any, where: str) -> None:
    if not isinstance(item, Mapping):
        raise ValueError(f"{where}: fusion group must be an object, got {type(item).__name__}")
    gid = item.get("group_id")
    if not isinstance(gid, str) or not gid:
        raise ValueError(f"{where}: fusion group requires a non-empty string 'group_id'")
    members = item.get("member_node_ids")
    if not isinstance(members, list) or not members or not all(isinstance(m, str) for m in members):
        raise ValueError(f"{where}: group {gid!r} requires a non-empty 'member_node_ids' string list")
    _check_fusion_kind(item.get("fusion_kind", "compute_hbm"), f"group {gid!r}")
    frac = item.get("comm_sm_fraction")
    if frac is not None and (
        isinstance(frac, bool)
        or not isinstance(frac, (int, float))
        or not 0.0 <= float(frac) <= MAX_COMM_SM_FRACTION
    ):
        raise ValueError(f"{where}: group {gid!r} comm_sm_fraction must be in [0, {MAX_COMM_SM_FRACTION}]")


def validate_graph_patch(patch: Any) -> None:
    """Structural validation of a ``graph_patch.json`` document (raises ``ValueError``)."""
    if not isinstance(patch, Mapping):
        raise ValueError("graph_patch must be a JSON object")
    version = patch.get("schema_version", GRAPH_PATCH_SCHEMA_VERSION)
    if version != GRAPH_PATCH_SCHEMA_VERSION:
        raise ValueError(f"Unsupported graph_patch schema_version {version!r}")
    unknown = set(patch) - {"schema_version", "fusion_groups", "unfuse"}
    if unknown:
        raise ValueError(f"graph_patch has unknown keys: {sorted(unknown)}")
    groups = patch.get("fusion_groups", [])
    if not isinstance(groups, list):
        raise ValueError("graph_patch.fusion_groups must be a list")
    for item in groups:
        _validate_group_item(item, "graph_patch")
    unfuse = patch.get("unfuse", [])
    if not isinstance(unfuse, list) or not all(isinstance(u, str) for u in unfuse):
        raise ValueError("graph_patch.unfuse must be a list of group id strings")


def _already_applied(graph: SimGraph, group_id: str, member_ids: list[str]) -> bool:
    node = node_map(graph).get(group_id)
    if node is None or node.op_type is not OpType.FUSED_SUPERNODE:
        return False
    current = {str(m.get("node_id")) for m in node.attributes.get("members", [])}
    return current == set(member_ids)


def apply_fusion_groups(
    graph: SimGraph,
    groups: list[Mapping[str, Any]],
    *,
    unfuse: list[str] | None = None,
    already_unfused: Iterable[str] = (),
    source: str = "custom",
) -> SimGraph:
    """Apply ``unfuse`` requests then explicit fusion ``groups`` (strict validation).

    Ids in ``already_unfused`` (e.g. preset groups suppressed upstream) are accepted
    as satisfied ``unfuse`` targets; any other id that is not a live supernode raises.
    """
    out = clone_graph(graph)
    nodes = node_map(out)
    satisfied = set(already_unfused)
    pending: list[str] = []
    for gid in dict.fromkeys(unfuse or []):
        if gid in nodes and nodes[gid].op_type is OpType.FUSED_SUPERNODE:
            pending.append(gid)
        elif gid not in satisfied:
            raise ValueError(f"graph_patch.unfuse references unknown fusion group {gid!r}")
    # Unfuse most-recent-first so positions restore exactly.
    pending.sort(key=lambda g: -int(nodes[g].attributes.get("fusion_ordinal", 0) or 0))
    for gid in pending:
        _unfuse_in_place(out, gid)

    seen_ids: set[str] = set()
    owner: dict[str, str] = {}
    for item in groups:
        _validate_group_item(item, source)
        gid = item["group_id"]
        if gid in seen_ids:
            raise ValueError(f"Duplicate fusion group id {gid!r}")
        seen_ids.add(gid)
        for m in item["member_node_ids"]:
            if m in owner:
                raise ValueError(
                    f"Node {m!r} appears in two fusion groups: {owner[m]!r} and {gid!r}"
                )
            owner[m] = gid
    for item in groups:
        gid = item["group_id"]
        members = list(item["member_node_ids"])
        if _already_applied(out, gid, members):
            continue
        _fuse_in_place(
            out,
            gid,
            members,
            str(item.get("fusion_kind", "compute_hbm")),
            item.get("comm_sm_fraction"),
            source,
        )
    return out


# --------------------------------------------------------------------------- #
# The pass                                                                    #
# --------------------------------------------------------------------------- #
class FusionPass(GraphPass):
    """Apply the deployment's fusion preset, then ``graph_patch`` and custom groups.

    Order: preset -> ``graph_patch.unfuse`` -> ``fusions.custom_fusion_groups``
    -> ``graph_patch.fusion_groups``.  Context keys: ``deployment`` (its
    ``fusions`` block), optional ``graph_patch`` dict and optional
    ``fusion_preset`` override.
    """

    name = "fusion_pass"

    def __init__(self, preset_loader: Callable[[str], FusionPreset] | None = None) -> None:
        self._preset_loader = preset_loader or get_fusion_preset

    def run(self, graph: SimGraph, context: dict[str, Any]) -> SimGraph:
        deployment = context.get("deployment") or {}
        fusions = deployment.get("fusions") or {}
        preset_name = context.get("fusion_preset") or fusions.get("preset") or "none"
        preset = self._preset_loader(str(preset_name))

        patch = context.get("graph_patch")
        if patch is None and fusions.get("graph_patch_path"):
            patch = load_graph_patch(fusions["graph_patch_path"])
        if patch is not None:
            validate_graph_patch(patch)
        patch = patch or {}

        custom = list(fusions.get("custom_fusion_groups") or [])
        patch_groups = list(patch.get("fusion_groups") or [])

        unfuse = list(patch.get("unfuse") or [])
        suppressed: set[str] = set()
        out = apply_preset(graph, preset, skip_group_ids=unfuse, skipped=suppressed)
        live = node_map(out)
        unresolved = [
            g for g in unfuse
            if g not in suppressed
            and not (g in live and live[g].op_type is OpType.FUSED_SUPERNODE)
        ]
        if unresolved:
            # On a rerun the members of an unfused preset group may already belong to
            # a patch group, so the preset no longer proposes it.  Accept ids that the
            # preset would create on the fully unfused graph (keeps the pass idempotent).
            suppressed |= set(unresolved) & preset_group_ids(unfuse_all(graph), preset)
        out = apply_fusion_groups(
            out,
            custom + patch_groups,
            unfuse=unfuse,
            already_unfused=suppressed,
            source="graph_patch",
        )
        errors = out.validate()
        if errors:  # pragma: no cover - defensive
            raise ValueError(f"FusionPass produced an invalid graph: {errors}")
        return out


__all__ = [
    "EPILOGUE_RULE",
    "FUSION_KINDS",
    "MEGAMOE_RULE",
    "QKV_RULE",
    "ChainRule",
    "FusionPass",
    "FusionPreset",
    "FusionRule",
    "NeighborPattern",
    "NodePattern",
    "SiblingRule",
    "StarRule",
    "apply_fusion_groups",
    "apply_preset",
    "check_fusible",
    "count_members",
    "fuse_group",
    "get_fusion_preset",
    "list_fusion_presets",
    "load_graph_patch",
    "register_fusion_preset",
    "rule_from_dict",
    "preset_group_ids",
    "unfuse_all",
    "unfuse_group",
    "unregister_fusion_preset",
    "validate_graph_patch",
]
