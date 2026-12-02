"""Canonical SimGraph IR (.simgraph.json) data structures and validation.

Core IR is strictly standard-library Python with zero hard dependency on PyTorch.
"""

from __future__ import annotations

import ast
import heapq
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from roofsim.ir.recipes import (
    RecipeBytesView,
    find_quant_recipe,
    get_quant_recipe,
    list_quant_recipes,
)


class OpType(str, Enum):
    GEMM = "gemm"
    GROUPED_GEMM = "grouped_gemm"
    ATTENTION = "attention"
    SPARSE_INDEXER = "sparse_indexer"
    MOE_ROUTER = "moe_router"
    MOE_FUSED = "moe_fused"
    NORM = "norm"
    ACTIVATION = "activation"
    ELEMENTWISE = "elementwise"
    EMBEDDING = "embedding"
    LM_HEAD = "lm_head"
    COLLECTIVE = "collective"
    KV_TRANSFER = "kv_transfer"
    MEMORY_PREFETCH = "memory_prefetch"
    FUSED_SUPERNODE = "fused_supernode"
    CUSTOM = "custom"


#: Backward-compatible ``name -> effective bytes per element`` mapping.  A
#: read-only live view of the quant recipe registry (:mod:`roofsim.ir.recipes`):
#: the values are derived from the bundled ``configs/quant_recipes/*.json`` and
#: recipes loaded at runtime appear here too.
DTYPE_DEFAULT_BYTES: Mapping[str, float] = RecipeBytesView()

#: Bytes per element assumed for a dtype that is not a known recipe (legacy rule).
FALLBACK_BYTES_PER_ELEM = 2.0


class SymbolicEvalError(ValueError):
    """Raised when a symbolic shape expression is invalid or not integer-valued."""


class UnboundSymbolError(SymbolicEvalError):
    """Raised when a symbolic expression references a name absent from the bindings."""

    def __init__(self, symbol: str) -> None:
        self.symbol = symbol
        super().__init__(f"Unbound symbolic dimension: {symbol!r}")


_ALLOWED_BINARY_OPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv)


def evaluate_shape_expr(expr: str, bindings: Mapping[str, int] | None = None) -> int:
    """Safely evaluate a symbolic shape expression.

    Supported grammar (a deliberately tiny subset of Python): integer literals,
    variable names, parentheses, unary ``+``/``-`` and binary ``+``, ``-``,
    ``*``, ``/``, ``//``.  True division (``/``) must yield an exact integer.
    Python's built-in ``eval`` is intentionally never used.
    """
    if not isinstance(expr, str):
        raise SymbolicEvalError(f"Shape expression must be a string, got {type(expr).__name__}")
    if bindings is None:
        bindings = {}
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise SymbolicEvalError(f"Invalid shape expression {expr!r}: {exc.msg}") from exc
    return _eval_ast_node(tree.body, expr, bindings)


def _eval_ast_node(node: ast.AST, expr: str, bindings: Mapping[str, int]) -> int:
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bool) or not isinstance(value, int):
            raise SymbolicEvalError(
                f"Shape expression {expr!r} contains non-integer literal {value!r}"
            )
        return value
    if isinstance(node, ast.Name):
        if node.id not in bindings:
            raise UnboundSymbolError(node.id)
        value = bindings[node.id]
        if isinstance(value, bool) or not isinstance(value, int):
            raise SymbolicEvalError(
                f"Binding {node.id!r} must be an integer, got {value!r}"
            )
        return value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _eval_ast_node(node.operand, expr, bindings)
        return -operand if isinstance(node.op, ast.USub) else operand
    if isinstance(node, ast.BinOp) and isinstance(node.op, _ALLOWED_BINARY_OPS):
        left = _eval_ast_node(node.left, expr, bindings)
        right = _eval_ast_node(node.right, expr, bindings)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if right == 0:
            raise SymbolicEvalError(f"Division by zero in shape expression {expr!r}")
        if isinstance(node.op, ast.Div):
            quotient, remainder = divmod(left, right)
            if remainder != 0:
                raise SymbolicEvalError(
                    f"Shape expression {expr!r} performs non-integer division "
                    f"({left} / {right}); use // for floor division"
                )
            return quotient
        return left // right  # ast.FloorDiv
    raise SymbolicEvalError(
        f"Unsupported syntax {type(node).__name__!r} in shape expression {expr!r}; "
        "only integers, names, parentheses and + - * / // are allowed"
    )


def evaluate_dimension(dim: int | str, bindings: Mapping[str, int] | None = None) -> int:
    """Resolve a single ``TensorMeta.shape`` entry to a non-negative integer."""
    if isinstance(dim, bool):
        raise SymbolicEvalError(f"Shape dimension must be an int or str, got {dim!r}")
    if isinstance(dim, int):
        if dim < 0:
            raise SymbolicEvalError(f"Shape dimension must be non-negative, got {dim}")
        return dim
    if not isinstance(dim, str):
        raise SymbolicEvalError(f"Shape dimension must be an int or str, got {dim!r}")
    value = evaluate_shape_expr(dim, bindings)
    if value < 0:
        raise SymbolicEvalError(
            f"Dimension expression {dim!r} evaluated to a negative value {value}"
        )
    return value


def _normalize_bindings(bindings: Mapping[str, int]) -> dict[str, int]:
    if not isinstance(bindings, Mapping):
        raise TypeError(f"bindings must be a mapping, got {type(bindings).__name__}")
    clean: dict[str, int] = {}
    for name, value in bindings.items():
        if not isinstance(name, str) or not name:
            raise ValueError(
                f"Symbolic binding names must be non-empty strings, got {name!r}"
            )
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"Binding {name!r} must be an integer, got {value!r}")
        if value < 0:
            raise ValueError(f"Binding {name!r} must be non-negative, got {value}")
        clean[name] = value
    return clean


@dataclass
class TensorMeta:
    name: str
    shape: list[int | str]
    dtype: str
    quant_recipe: str | None = None
    bytes_per_elem: float | None = None

    def effective_bytes_per_elem(self) -> float:
        """Storage bytes per element, derived from the quant recipe registry.

        Precedence: explicit ``bytes_per_elem`` > ``quant_recipe`` (must be a
        registered recipe, else ``ValueError`` listing the known ones) >
        ``dtype`` looked up as a recipe > :data:`FALLBACK_BYTES_PER_ELEM`.
        """
        if self.bytes_per_elem is not None:
            return self.bytes_per_elem
        if self.quant_recipe:
            return get_quant_recipe(self.quant_recipe).bytes_per_elem
        recipe = find_quant_recipe(self.dtype)
        return recipe.bytes_per_elem if recipe is not None else FALLBACK_BYTES_PER_ELEM

    def numel(self, bindings: Mapping[str, int] | None = None) -> int:
        """Total element count, resolving any symbolic dimensions via ``bindings``.

        Raises ``UnboundSymbolError`` (a ``ValueError``) if a referenced symbol is
        missing, and ``SymbolicEvalError`` for invalid expressions or division by zero.
        """
        total = 1
        for dim in self.shape:
            total *= evaluate_dimension(dim, bindings)
        return total

    def nbytes(self, bindings: Mapping[str, int] | None = None) -> float:
        """Storage footprint in bytes using ``effective_bytes_per_elem``.

        Sub-byte quantization (e.g. ``mxfp4`` at 0.53125 B/elem) means the result
        is a float rather than necessarily an integer.
        """
        return self.numel(bindings) * self.effective_bytes_per_elem()

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
        }
        if self.quant_recipe is not None:
            out["quant_recipe"] = self.quant_recipe
        if self.bytes_per_elem is not None:
            out["bytes_per_elem"] = self.bytes_per_elem
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TensorMeta:
        return cls(
            name=str(data["name"]),
            shape=list(data["shape"]),
            dtype=str(data["dtype"]),
            quant_recipe=data.get("quant_recipe"),
            bytes_per_elem=data.get("bytes_per_elem"),
        )


@dataclass
class LayerGroup:
    """A folded block of ``repeat`` identical layers, and the IR's phase switch.

    ``active_in_phases`` is the single declaration of phase membership for every
    member node (see :meth:`SimGraph.nodes_for_phase`).  A ``repeat = 1`` group is
    legitimate and may exist purely to gate a block to a phase (e.g. a prefill-only
    VLM patch embedding); nodes outside every group run in all phases.
    """

    group_id: str
    repeat: int
    stage: str = "decoder"
    display_name: str | None = None
    active_in_phases: list[str] = field(default_factory=lambda: ["prefill", "decode"])
    ui_layout: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "group_id": self.group_id,
            "repeat": self.repeat,
            "stage": self.stage,
            "active_in_phases": list(self.active_in_phases),
        }
        if self.display_name is not None:
            out["display_name"] = self.display_name
        if self.ui_layout is not None:
            out["ui_layout"] = dict(self.ui_layout)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LayerGroup:
        return cls(
            group_id=str(data["group_id"]),
            repeat=int(data["repeat"]),
            stage=str(data.get("stage", "decoder")),
            display_name=data.get("display_name"),
            active_in_phases=list(data.get("active_in_phases", ["prefill", "decode"])),
            ui_layout=data.get("ui_layout"),
        )


@dataclass
class SimNode:
    node_id: str
    op_type: OpType
    inputs: list[TensorMeta] = field(default_factory=list)
    weights: list[TensorMeta] = field(default_factory=list)
    outputs: list[TensorMeta] = field(default_factory=list)
    name: str | None = None
    layer_group_id: str | None = None
    compute_dtype: str = "bf16"
    attributes: dict[str, Any] = field(default_factory=dict)
    execution: dict[str, Any] = field(default_factory=dict)
    ui_layout: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "node_id": self.node_id,
            "op_type": self.op_type.value if isinstance(self.op_type, OpType) else str(self.op_type),
            "inputs": [t.to_dict() for t in self.inputs],
            "weights": [t.to_dict() for t in self.weights],
            "outputs": [t.to_dict() for t in self.outputs],
            "compute_dtype": self.compute_dtype,
            "attributes": dict(self.attributes),
            "execution": dict(self.execution),
        }
        if self.name is not None:
            out["name"] = self.name
        if self.layer_group_id is not None:
            out["layer_group_id"] = self.layer_group_id
        if self.ui_layout is not None:
            out["ui_layout"] = dict(self.ui_layout)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimNode:
        return cls(
            node_id=str(data["node_id"]),
            op_type=OpType(data["op_type"]),
            inputs=[TensorMeta.from_dict(x) for x in data.get("inputs", [])],
            weights=[TensorMeta.from_dict(x) for x in data.get("weights", [])],
            outputs=[TensorMeta.from_dict(x) for x in data.get("outputs", [])],
            name=data.get("name"),
            layer_group_id=data.get("layer_group_id"),
            compute_dtype=str(data.get("compute_dtype", "bf16")),
            attributes=dict(data.get("attributes", {})),
            execution=dict(data.get("execution", {})),
            ui_layout=data.get("ui_layout"),
        )


@dataclass
class SimEdge:
    src: str
    dst: str
    edge_kind: str = "tensor"
    tensor_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "src": self.src,
            "dst": self.dst,
            "edge_kind": self.edge_kind,
        }
        if self.tensor_name is not None:
            out["tensor_name"] = self.tensor_name
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimEdge:
        return cls(
            src=str(data["src"]),
            dst=str(data["dst"]),
            edge_kind=str(data.get("edge_kind", "tensor")),
            tensor_name=data.get("tensor_name"),
        )


@dataclass
class SimGraph:
    graph_id: str
    source_frontend: str = "declarative_spec"
    schema_version: str = "0.1"
    model_name: str = ""
    symbolic_dims: dict[str, int | str] = field(default_factory=dict)
    layer_groups: list[LayerGroup] = field(default_factory=list)
    nodes: list[SimNode] = field(default_factory=list)
    edges: list[SimEdge] = field(default_factory=list)

    def validate(self) -> list[str]:
        """Return a list of structural validation errors (empty if valid)."""
        errors: list[str] = []
        if self.schema_version != "0.1":
            errors.append(f"Unsupported schema_version: {self.schema_version}")
        group_ids = {g.group_id for g in self.layer_groups}
        node_ids: set[str] = set()
        for n in self.nodes:
            if n.node_id in node_ids:
                errors.append(f"Duplicate node_id: {n.node_id}")
            node_ids.add(n.node_id)
            if n.layer_group_id is not None and n.layer_group_id not in group_ids:
                errors.append(f"Node {n.node_id} references unknown layer_group_id: {n.layer_group_id}")
            for t in (*n.inputs, *n.weights, *n.outputs):
                if t.quant_recipe and t.bytes_per_elem is None and find_quant_recipe(t.quant_recipe) is None:
                    errors.append(
                        f"Node {n.node_id} tensor {t.name!r} references unknown quant_recipe "
                        f"{t.quant_recipe!r}; known recipes: {', '.join(list_quant_recipes())}"
                    )
        adj: dict[str, list[str]] = {nid: [] for nid in node_ids}
        indeg: dict[str, int] = {nid: 0 for nid in node_ids}
        for e in self.edges:
            if e.src not in node_ids:
                errors.append(f"Edge references unknown src node: {e.src}")
            if e.dst not in node_ids:
                errors.append(f"Edge references unknown dst node: {e.dst}")
            if e.src in node_ids and e.dst in node_ids:
                adj[e.src].append(e.dst)
                indeg[e.dst] += 1
        # Acyclicity check (Kahn's algorithm)
        queue = [nid for nid, deg in indeg.items() if deg == 0]
        visited = 0
        while queue:
            u = queue.pop()
            visited += 1
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    queue.append(v)
        if visited != len(node_ids):
            errors.append("SimGraph contains at least one cycle; must be a DAG.")
        return errors

    # ------------------------------------------------------------------
    # Layer-group helpers
    # ------------------------------------------------------------------
    def get_layer_group_map(self) -> dict[str, LayerGroup]:
        """Return ``group_id`` -> :class:`LayerGroup` for all declared groups."""
        return {group.group_id: group for group in self.layer_groups}

    def _require_group(self, group_id: str) -> LayerGroup:
        group = self.get_layer_group_map().get(group_id)
        if group is None:
            raise ValueError(f"Node references unknown layer group {group_id!r}")
        return group

    def effective_repeat(self, node: SimNode) -> int:
        """Number of physical layers represented by ``node`` (1 if ungrouped)."""
        if node.layer_group_id is None:
            return 1
        return self._require_group(node.layer_group_id).repeat

    def nodes_for_phase(self, phase: str) -> list[SimNode]:
        """Return nodes active in ``phase`` (``"prefill"`` or ``"decode"``).

        Ungrouped nodes are phase-agnostic and always included.  Grouped nodes are
        filtered purely from each ``LayerGroup.active_in_phases`` declaration, so
        no model-, encoder-, or decoder-specific identifiers are hardcoded here.
        Layer groups are the *only* phase switch (``docs/ARCHITECTURE.md`` §3):
        to gate a single block (e.g. a VLM patch embedding) wrap it in a
        ``repeat = 1`` group; there is no node-level override.
        """
        if phase not in ("prefill", "decode"):
            raise ValueError(f"phase must be 'prefill' or 'decode', got {phase!r}")
        groups = self.get_layer_group_map()
        selected: list[SimNode] = []
        for node in self.nodes:
            if node.layer_group_id is None:
                selected.append(node)
                continue
            group = groups.get(node.layer_group_id)
            if group is None:
                raise ValueError(
                    f"Node {node.node_id!r} references unknown layer group "
                    f"{node.layer_group_id!r}"
                )
            if phase in group.active_in_phases:
                selected.append(node)
        return selected

    # ------------------------------------------------------------------
    # Symbolic specialization
    # ------------------------------------------------------------------
    @staticmethod
    def _specialize_tensor(
        tensor: TensorMeta,
        bindings: Mapping[str, int],
        unresolved: set[str],
    ) -> TensorMeta:
        new_shape: list[int | str] = []
        for dim in tensor.shape:
            if isinstance(dim, int) and not isinstance(dim, bool):
                new_shape.append(evaluate_dimension(dim))
                continue
            if not isinstance(dim, str):
                raise SymbolicEvalError(
                    f"Tensor {tensor.name!r} shape entry must be int or str, got {dim!r}"
                )
            try:
                new_shape.append(evaluate_dimension(dim, bindings))
            except UnboundSymbolError as exc:
                unresolved.add(exc.symbol)
                new_shape.append(dim)
        return TensorMeta(
            name=tensor.name,
            shape=new_shape,
            dtype=tensor.dtype,
            quant_recipe=tensor.quant_recipe,
            bytes_per_elem=tensor.bytes_per_elem,
        )

    def specialize(
        self,
        bindings: Mapping[str, int],
        *,
        strict: bool = False,
    ) -> SimGraph:
        """Return a new graph with symbolic dimensions bound to concrete integers.

        Integer values already present in ``symbolic_dims`` participate as implicit
        bindings.  Dimensions that remain unbound are preserved as strings unless
        ``strict=True``, in which case a ``ValueError`` listing them is raised.
        Invalid expressions and division by zero always raise ``ValueError``.
        """
        clean = _normalize_bindings(bindings)
        effective: dict[str, int] = {
            name: value
            for name, value in self.symbolic_dims.items()
            if isinstance(value, int) and not isinstance(value, bool)
        }
        effective.update(clean)
        merged = dict(self.symbolic_dims)
        merged.update(clean)

        new_graph = SimGraph.from_dict(self.to_dict())
        new_graph.symbolic_dims = merged
        unresolved: set[str] = set()
        for node in new_graph.nodes:
            node.inputs = [
                self._specialize_tensor(tensor, effective, unresolved)
                for tensor in node.inputs
            ]
            node.weights = [
                self._specialize_tensor(tensor, effective, unresolved)
                for tensor in node.weights
            ]
            node.outputs = [
                self._specialize_tensor(tensor, effective, unresolved)
                for tensor in node.outputs
            ]
        if strict and unresolved:
            raise ValueError(
                "Strict specialization failed; unbound symbolic dimensions: "
                + ", ".join(sorted(unresolved))
            )
        return new_graph

    # ------------------------------------------------------------------
    # Topological ordering
    # ------------------------------------------------------------------
    def topological_order(self) -> list[SimNode]:
        """Return a deterministic Kahn topological ordering of the DAG.

        Ties are broken by the node's position in ``self.nodes`` so repeated calls
        yield identical output.  Raises ``ValueError`` for duplicate node ids,
        dangling edges, or cycles.
        """
        node_by_id: dict[str, SimNode] = {}
        order_index: dict[str, int] = {}
        for index, node in enumerate(self.nodes):
            if node.node_id in node_by_id:
                raise ValueError(f"Duplicate node_id in graph: {node.node_id!r}")
            node_by_id[node.node_id] = node
            order_index[node.node_id] = index

        indegree: dict[str, int] = dict.fromkeys(node_by_id, 0)
        adjacency: dict[str, list[str]] = {nid: [] for nid in node_by_id}
        for edge in self.edges:
            if edge.src not in node_by_id:
                raise ValueError(f"Edge references unknown src node: {edge.src!r}")
            if edge.dst not in node_by_id:
                raise ValueError(f"Edge references unknown dst node: {edge.dst!r}")
            adjacency[edge.src].append(edge.dst)
            indegree[edge.dst] += 1

        heap = [(order_index[nid], nid) for nid, deg in indegree.items() if deg == 0]
        heapq.heapify(heap)
        ordered: list[str] = []
        while heap:
            _, nid = heapq.heappop(heap)
            ordered.append(nid)
            for nxt in adjacency[nid]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    heapq.heappush(heap, (order_index[nxt], nxt))
        if len(ordered) != len(node_by_id):
            raise ValueError("SimGraph contains a cycle; topological order is undefined")
        return [node_by_id[nid] for nid in ordered]

    # ------------------------------------------------------------------
    # Layer-group unfolding
    # ------------------------------------------------------------------
    @staticmethod
    def _expanded_node_id(node_id: str, layer_index: int) -> str:
        return f"{node_id}__L{layer_index}"

    def expand_layer_groups(self) -> SimGraph:
        """Unfold repeated layer groups into an explicit, flat DAG.

        For every group with ``repeat = R`` each member node is cloned ``R`` times
        (``<node_id>__L<index>``).  Semantics of the unfolded graph:

        * Intra-group edges are replicated per copy (``A__L0 -> B__L0``, ...).
        * The implicit inter-layer recurrence between stacked copies is
          materialized by connecting every sink (no outgoing intra-group edge)
          of copy ``i`` to every source (no incoming intra-group edge) of
          copy ``i + 1``.
        * An edge entering a group from outside attaches to copy ``0``; an edge
          leaving a group attaches from the last copy.  Edges between two groups
          attach the source group's last copy to the destination group's first
          copy, preserving stage ordering.

        Ungrouped nodes are preserved untouched, all copies are cleared of
        ``layer_group_id``, and ``layer_groups`` is emptied because the result is
        fully physical.  The returned graph is a new object; ``self`` is unchanged.
        """
        groups = self.get_layer_group_map()
        node_by_id: dict[str, SimNode] = {}
        for node in self.nodes:
            if node.node_id in node_by_id:
                raise ValueError(f"Duplicate node_id in graph: {node.node_id!r}")
            node_by_id[node.node_id] = node

        grouped_nodes: dict[str, list[str]] = {}
        for node in self.nodes:
            if node.layer_group_id is not None:
                if node.layer_group_id not in groups:
                    raise ValueError(
                        f"Node {node.node_id!r} references unknown layer group "
                        f"{node.layer_group_id!r}"
                    )
                grouped_nodes.setdefault(node.layer_group_id, []).append(node.node_id)

        intra_in: dict[str, dict[str, set[str]]] = {
            gid: {nid: set() for nid in nids} for gid, nids in grouped_nodes.items()
        }
        intra_out: dict[str, dict[str, set[str]]] = {
            gid: {nid: set() for nid in nids} for gid, nids in grouped_nodes.items()
        }
        for edge in self.edges:
            if edge.src not in node_by_id:
                raise ValueError(f"Edge references unknown src node: {edge.src!r}")
            if edge.dst not in node_by_id:
                raise ValueError(f"Edge references unknown dst node: {edge.dst!r}")
            src_group = node_by_id[edge.src].layer_group_id
            dst_group = node_by_id[edge.dst].layer_group_id
            if src_group is not None and src_group == dst_group:
                intra_out[src_group][edge.src].add(edge.dst)
                intra_in[dst_group][edge.dst].add(edge.src)

        sources = {
            gid: [nid for nid in nids if not intra_in[gid][nid]]
            for gid, nids in grouped_nodes.items()
        }
        sinks = {
            gid: [nid for nid in nids if not intra_out[gid][nid]]
            for gid, nids in grouped_nodes.items()
        }

        expanded_nodes: list[SimNode] = []
        id_map: dict[tuple[str, int, str], str] = {}
        used_ids: set[str] = set()
        for node in self.nodes:
            if node.layer_group_id is None:
                if node.node_id in used_ids:
                    raise ValueError(f"Duplicate node_id: {node.node_id!r}")
                used_ids.add(node.node_id)
                expanded_nodes.append(SimNode.from_dict(node.to_dict()))
                continue
            repeat = groups[node.layer_group_id].repeat
            for layer_index in range(repeat):
                clone = SimNode.from_dict(node.to_dict())
                clone.node_id = self._expanded_node_id(node.node_id, layer_index)
                if clone.node_id in used_ids:
                    raise ValueError(
                        f"Expanded node id collision at {clone.node_id!r}; "
                        "rename the conflicting node"
                    )
                clone.layer_group_id = None
                used_ids.add(clone.node_id)
                expanded_nodes.append(clone)
                id_map[(node.layer_group_id, layer_index, node.node_id)] = clone.node_id

        expanded_edges: list[SimEdge] = []
        seen_edges: set[tuple[str, str, str, str | None]] = set()

        def add_edge(src: str, dst: str, kind: str, tensor_name: str | None) -> None:
            key = (src, dst, kind, tensor_name)
            if key in seen_edges:
                return
            seen_edges.add(key)
            expanded_edges.append(
                SimEdge(src=src, dst=dst, edge_kind=kind, tensor_name=tensor_name)
            )

        for edge in self.edges:
            src_group = node_by_id[edge.src].layer_group_id
            dst_group = node_by_id[edge.dst].layer_group_id
            if src_group is None and dst_group is None:
                add_edge(edge.src, edge.dst, edge.edge_kind, edge.tensor_name)
            elif src_group is None:
                assert dst_group is not None  # narrowed by the branch above
                add_edge(
                    edge.src,
                    id_map[(dst_group, 0, edge.dst)],
                    edge.edge_kind,
                    edge.tensor_name,
                )
            elif dst_group is None:
                add_edge(
                    id_map[(src_group, groups[src_group].repeat - 1, edge.src)],
                    edge.dst,
                    edge.edge_kind,
                    edge.tensor_name,
                )
            elif src_group == dst_group:
                for layer_index in range(groups[src_group].repeat):
                    add_edge(
                        id_map[(src_group, layer_index, edge.src)],
                        id_map[(dst_group, layer_index, edge.dst)],
                        edge.edge_kind,
                        edge.tensor_name,
                    )
            else:
                add_edge(
                    id_map[(src_group, groups[src_group].repeat - 1, edge.src)],
                    id_map[(dst_group, 0, edge.dst)],
                    edge.edge_kind,
                    edge.tensor_name,
                )

        # Materialize the implicit inter-layer recurrence between stacked copies.
        for gid, group in groups.items():
            if gid not in grouped_nodes:
                continue
            for layer_index in range(group.repeat - 1):
                for sink_id in sinks[gid]:
                    for source_id in sources[gid]:
                        add_edge(
                            id_map[(gid, layer_index, sink_id)],
                            id_map[(gid, layer_index + 1, source_id)],
                            "tensor",
                            None,
                        )

        expanded = SimGraph.from_dict(self.to_dict())
        expanded.layer_groups = []
        expanded.nodes = expanded_nodes
        expanded.edges = expanded_edges
        errors = expanded.validate()
        if errors:
            raise ValueError("Expanded SimGraph is invalid: " + "; ".join(errors))
        return expanded

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "graph_id": self.graph_id,
            "model_name": self.model_name,
            "source_frontend": self.source_frontend,
            "symbolic_dims": dict(self.symbolic_dims),
            "layer_groups": [g.to_dict() for g in self.layer_groups],
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimGraph:
        return cls(
            schema_version=str(data.get("schema_version", "0.1")),
            graph_id=str(data["graph_id"]),
            model_name=str(data.get("model_name", "")),
            source_frontend=str(data.get("source_frontend", "declarative_spec")),
            symbolic_dims=dict(data.get("symbolic_dims", {})),
            layer_groups=[LayerGroup.from_dict(g) for g in data.get("layer_groups", [])],
            nodes=[SimNode.from_dict(n) for n in data.get("nodes", [])],
            edges=[SimEdge.from_dict(e) for e in data.get("edges", [])],
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json() + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> SimGraph:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
