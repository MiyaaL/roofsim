"""Internal graph-surgery helpers shared by the lowering passes.

Pure standard library.  Every helper operates on an already-cloned graph; the
public passes are responsible for cloning their input (see :func:`clone_graph`).
"""

from __future__ import annotations

import copy
from collections import deque
from collections.abc import Iterable

from roofsim.ir.simgraph import OpType, SimEdge, SimGraph, SimNode, TensorMeta

#: Edge kinds that carry an activation tensor (eligible for collective insertion).
DATA_EDGE_KINDS = frozenset({"tensor"})


def clone_graph(graph: SimGraph) -> SimGraph:
    """Deep-copy ``graph`` so nested ``attributes``/``execution`` are never shared."""
    return copy.deepcopy(graph)


def node_map(graph: SimGraph) -> dict[str, SimNode]:
    return {node.node_id: node for node in graph.nodes}


def successors(graph: SimGraph) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {node.node_id: [] for node in graph.nodes}
    for edge in graph.edges:
        if edge.src in out and edge.dst not in out[edge.src]:
            out[edge.src].append(edge.dst)
    return out


def predecessors(graph: SimGraph) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {node.node_id: [] for node in graph.nodes}
    for edge in graph.edges:
        if edge.dst in out and edge.src not in out[edge.dst]:
            out[edge.dst].append(edge.src)
    return out


def reachable(start: Iterable[str], adjacency: dict[str, list[str]]) -> set[str]:
    """Nodes reachable from ``start`` (inclusive) following ``adjacency``."""
    seen: set[str] = set()
    queue = deque(start)
    while queue:
        nid = queue.popleft()
        if nid in seen:
            continue
        seen.add(nid)
        queue.extend(adjacency.get(nid, ()))
    return seen


def ancestors(graph: SimGraph, node_id: str) -> set[str]:
    """Strict ancestors of ``node_id``."""
    preds = predecessors(graph)
    return reachable(preds.get(node_id, ()), preds)


def edge_key(edge: SimEdge) -> tuple[str, str, str, str | None]:
    return (edge.src, edge.dst, edge.edge_kind, edge.tensor_name)


def op_value(node: SimNode) -> str:
    return node.op_type.value if isinstance(node.op_type, OpType) else str(node.op_type)


def member_dicts(node: SimNode) -> list[dict]:
    """Original member dicts of a ``fused_supernode`` (empty list otherwise)."""
    if node.op_type is not OpType.FUSED_SUPERNODE:
        return []
    members = node.attributes.get("members")
    return list(members) if isinstance(members, list) else []


def member_op_types(node: SimNode) -> list[str]:
    """Op types represented by ``node``: itself, or its members for a supernode."""
    members = member_dicts(node)
    if members:
        return [str(m.get("op_type")) for m in members]
    return [op_value(node)]


def is_collective(node: SimNode, kind: str | None = None) -> bool:
    if node.op_type is not OpType.COLLECTIVE:
        return False
    return kind is None or node.attributes.get("collective_kind") == kind


def find_tensor(node: SimNode, name: str | None, *, outputs: bool) -> TensorMeta | None:
    if name is None:
        return None
    for tensor in node.outputs if outputs else node.inputs:
        if tensor.name == name:
            return tensor
    return None


def unique_node_id(graph: SimGraph, base: str) -> str:
    existing = {node.node_id for node in graph.nodes}
    if base not in existing:
        return base
    index = 1
    while f"{base}_{index}" in existing:
        index += 1
    return f"{base}_{index}"


def insert_node_after(graph: SimGraph, anchor_id: str | None, node: SimNode) -> None:
    """Insert ``node`` right after ``anchor_id`` in ``graph.nodes`` (append if absent)."""
    for index, existing in enumerate(graph.nodes):
        if existing.node_id == anchor_id:
            graph.nodes.insert(index + 1, node)
            return
    graph.nodes.append(node)


def interpose_node(
    graph: SimGraph,
    src_id: str,
    tensor_name: str,
    reroute: list[SimEdge],
    new_node: SimNode,
) -> None:
    """Splice ``new_node`` between ``src_id`` and the destinations of ``reroute``.

    ``reroute`` are existing ``src_id -> dst`` edges carrying ``tensor_name``.  The
    new node consumes ``tensor_name`` and produces ``new_node.outputs[0]``; each
    destination's matching input is renamed to that output (shape preserved) and
    rewired.  Edge list order is preserved: the first rerouted edge becomes
    ``src -> new``, immediately followed by the ``new -> dst`` edges.
    """
    nodes = node_map(graph)
    out_tensor = new_node.outputs[0]
    reroute_ids = {id(e) for e in reroute}
    new_edges: list[SimEdge] = []
    spliced = False
    for edge in graph.edges:
        if id(edge) not in reroute_ids:
            new_edges.append(edge)
            continue
        if not spliced:
            new_edges.append(SimEdge(src_id, new_node.node_id, edge.edge_kind, tensor_name))
            spliced = True
        new_edges.append(SimEdge(new_node.node_id, edge.dst, edge.edge_kind, out_tensor.name))
        dst = nodes[edge.dst]
        dst.inputs = [
            TensorMeta(
                name=out_tensor.name,
                shape=list(t.shape),
                dtype=t.dtype,
                quant_recipe=t.quant_recipe,
                bytes_per_elem=t.bytes_per_elem,
            )
            if t.name == tensor_name
            else t
            for t in dst.inputs
        ]
    graph.edges = new_edges
    insert_node_after(graph, src_id, new_node)
