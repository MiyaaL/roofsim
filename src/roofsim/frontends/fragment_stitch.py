"""Stitch graph-break fragments of an online ``torch.compile`` capture into one model graph (M4-01c).

Pure standard library: no PyTorch import, so it is unit-testable on synthetic
fragment sequences.  :mod:`roofsim.frontends.runtime_hook` feeds it.

Problem
-------
A production runtime compiles its forward with TorchDynamo, which splits it
at every call it cannot trace (a graph break), typically the attention
kernel.  The ``torch.compile`` backend then receives many small FX
*fragments* instead of one model graph.  Converted one by one they show
neither attention nor the model structure.

Inputs
------
* :class:`FragmentSpec`: one compiled fragment, already converted to a
  canonical :class:`~roofsim.ir.simgraph.SimGraph`, plus how its placeholders
  and outputs relate to its nodes.
* :class:`FragmentCall`: one runtime execution of a fragment, with the
  identity (:class:`TensorRef`: storage, offset, shape, stride, dtype) of every
  tensor passed in and returned.  Tensor identity links a fragment's outputs
  to the inputs of later fragments.

Algorithm (per forward, in execution order)
-------------------------------------------
1. A fragment input whose tensor was returned by an earlier fragment gets an
   edge from that fragment's producing node.  Inputs Dynamo restores from the
   value stack at a resume point (``___stack<n>`` sources) are trusted only if
   the *immediately preceding* fragment returned them; otherwise the value
   came from the untraced call (and an earlier producer with the same address
   is a stale, re-used allocation).
2. **Graph-break boundaries.**  Fragment outputs no later fragment reads are
   *pending*: untraced code consumed them.  When a fragment reads a tensor no
   fragment produced while outputs are pending, the code between the two
   fragments is a boundary node built from its inputs (the pending tensors)
   and outputs (the unknown tensors), the way the offline
   ``roofsim_capture::attention`` stub declares attention:
   * ``attention`` when it reads a ``[tokens, heads, head_dim]`` query plus KV
     caches (rank >= 3, not token-major) and returns ``[tokens, heads, v_dim]``.
     Head counts come from those shapes; the KV head count from the in-step
     ``[tokens, kv_heads, head_dim]`` key seen since the previous boundary (or,
     failing that, a cache axis dividing the query head count).  The KV cache
     is declared canonically as ``[B, S_ctx, kv_heads * head_dim]``.
   * otherwise a ``custom`` node marked ``unrecovered`` (reported, never silent).
   Any other unknown tensor is an external input (runtime state such as
   positions, the KV pool, an output buffer).
3. Fragment weights are matched by tensor identity too: a parameter already
   owned by an earlier node (tied embeddings) is a tied input of later nodes.

Dynamic-shape fragments (one compile serving every size, e.g. a runtime that
marks the token axis dynamic) carry Dynamo symbols (``s0``, ``s72``, ...) in
their shapes.  Each call binds them to concrete sizes by comparing the
symbolic shape of every node input fed by a tensor placeholder with the
runtime shape of that tensor; the stitched forward is concrete, like one of a
static-shape capture, and the across-forward step below re-symbolizes it.

Each stitched forward is labelled with a **phase** (:func:`forward_phase`):
``prefill`` when it computes more token positions than it samples
(``lm_head`` rows < tokens), ``decode`` when they match; without an
``lm_head`` in the captured graph the caller's ``decode_max_tokens`` (the
largest number of sequences decoding at once) decides.

Across forwards: each distinct fragment sequence is stitched once; the
forwards run for different batch sizes are aligned node by node and every
dimension equal to ``k * tokens`` in all of them becomes symbolic
(``B*S_new``), see :func:`symbolize_variants`.  ``lm_head`` rows are per
sequence (``B``).  Repeated layers are then folded into a ``LayerGroup``.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from roofsim.frontends.capture_ops import classify_attention
from roofsim.frontends.layer_folding import fold_repeated_blocks
from roofsim.ir.simgraph import OpType, SimEdge, SimGraph, SimNode, TensorMeta

TOKEN_SYMBOL = "B*S_new"
BATCH_SYMBOL = "B"
CONTEXT_SYMBOL = "S_ctx"
BOUNDARY_ATTENTION_OP = "graph_break::attention"
BOUNDARY_OPAQUE_OP = "graph_break::opaque"
_FLOAT_PREFIXES = ("fp", "bf", "mxfp")
_STACK_SOURCE = re.compile(r"___stack\d+")

#: Placeholder kinds.  ``weight`` / ``table`` tensors are read inside nodes (a
#: ``table`` is a derived lookup constant attached to no node); ``activation``
#: values flow between nodes; ``other`` placeholders are not tensors.
PLACEHOLDER_KINDS = ("weight", "table", "activation", "other")


def is_stack_source(source: str | None) -> bool:
    """True for Dynamo resume-function inputs restored from the value stack (``L['___stack0']``)."""
    return bool(source) and _STACK_SOURCE.search(source) is not None


# --------------------------------------------------------------------------- #
# Data model                                                                  #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TensorRef:
    """Runtime identity of one tensor passed to / returned by a fragment call."""

    key: str
    shape: tuple[int, ...]
    dtype: str
    bytes_per_elem: float | None = None
    #: Identity of the underlying memory (address, dtype, numel), shared by views.
    alias: str | None = None

    def to_list(self) -> list[Any]:
        return [self.key, list(self.shape), self.dtype, self.bytes_per_elem, self.alias]

    @classmethod
    def from_list(cls, data: Sequence[Any] | None) -> TensorRef | None:
        if data is None:
            return None
        key, shape, dtype = data[0], data[1], data[2]
        nbytes = data[3] if len(data) > 3 else None
        alias = data[4] if len(data) > 4 else None
        return cls(key=str(key), shape=tuple(int(d) for d in shape), dtype=str(dtype), bytes_per_elem=nbytes,
                   alias=alias)

    @property
    def rank(self) -> int:
        return len(self.shape)

    @property
    def is_float(self) -> bool:
        return self.dtype.startswith(_FLOAT_PREFIXES)

    def meta(self, name: str, shape: Sequence[int | str] | None = None) -> TensorMeta:
        return TensorMeta(name=name, shape=list(self.shape if shape is None else shape), dtype=self.dtype,
                          bytes_per_elem=self.bytes_per_elem)


@dataclass(frozen=True)
class PlaceholderSpec:
    """One fragment input.

    ``stack``: restored from Dynamo's value stack at a resume point;
    ``local``: a plain frame argument (``L['x']``), as opposed to runtime state
    reached through an attribute (``L['self'].kv_pool.k_buffer[0]``).  Only
    ``stack`` / ``local`` activations can be results of untraced code.
    """

    name: str
    kind: str = "activation"
    weight_key: str | None = None
    stack: bool = False
    local: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "weight_key": self.weight_key, "stack": self.stack,
                "local": self.local}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PlaceholderSpec:
        return cls(name=str(data["name"]), kind=str(data.get("kind", "activation")),
                   weight_key=data.get("weight_key"), stack=bool(data.get("stack", False)),
                   local=bool(data.get("local", True)))


@dataclass(frozen=True)
class OutputSpec:
    """What one returned fragment value is.

    ``nodes``: SimNode ids producing it (the last one is the producer);
    ``passthrough``: placeholder indices it merely re-exposes (a view).
    """

    nodes: tuple[str, ...] = ()
    passthrough: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"nodes": list(self.nodes), "passthrough": list(self.passthrough)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OutputSpec:
        return cls(nodes=tuple(data.get("nodes") or ()), passthrough=tuple(int(i) for i in data.get("passthrough") or ()))


@dataclass
class FragmentSpec:
    fragment_id: str
    graph: SimGraph
    placeholders: list[PlaceholderSpec]
    outputs: list[OutputSpec]
    #: node id -> ``(placeholder index, input tensor name)`` pairs: the fragment
    #: inputs the node reads and which of its input tensors carries each.
    node_inputs: dict[str, list[tuple[int, str]]] = field(default_factory=dict)
    #: Dynamo frame id (the compiled code object), for forward splitting.
    frame_id: int | None = None
    num_fx_nodes: int = 0

    def weight_index(self) -> dict[str, int]:
        return {p.weight_key: i for i, p in enumerate(self.placeholders) if p.weight_key and p.kind == "weight"}

    def to_dict(self) -> dict[str, Any]:
        """JSON form without the graph (stored next to it as ``<id>.simgraph.json``)."""
        return {
            "fragment_id": self.fragment_id,
            "frame_id": self.frame_id,
            "num_fx_nodes": self.num_fx_nodes,
            "placeholders": [p.to_dict() for p in self.placeholders],
            "outputs": [o.to_dict() for o in self.outputs],
            "node_inputs": {k: [[i, t] for i, t in v] for k, v in sorted(self.node_inputs.items())},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], graph: SimGraph) -> FragmentSpec:
        return cls(
            fragment_id=str(data["fragment_id"]),
            graph=graph,
            placeholders=[PlaceholderSpec.from_dict(p) for p in data.get("placeholders") or ()],
            outputs=[OutputSpec.from_dict(o) for o in data.get("outputs") or ()],
            node_inputs={str(k): [(int(i), str(t)) for i, t in v] for k, v in (data.get("node_inputs") or {}).items()},
            frame_id=data.get("frame_id"),
            num_fx_nodes=int(data.get("num_fx_nodes", 0)),
        )


@dataclass(frozen=True)
class FragmentCall:
    fragment_id: str
    inputs: tuple[TensorRef | None, ...]
    outputs: tuple[TensorRef | None, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"f": self.fragment_id, "in": [r.to_list() if r else None for r in self.inputs],
                "out": [r.to_list() if r else None for r in self.outputs]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FragmentCall:
        return cls(fragment_id=str(data["f"]), inputs=tuple(TensorRef.from_list(r) for r in data.get("in") or ()),
                   outputs=tuple(TensorRef.from_list(r) for r in data.get("out") or ()))


@dataclass
class Boundary:
    """One synthesized graph-break boundary node."""

    node_id: str
    kind: str  # "attention" | "opaque"
    before_call: int
    inputs: list[list[int]]
    outputs: list[list[int]]
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"node_id": self.node_id, "kind": self.kind, "before_call": self.before_call,
                "inputs": self.inputs, "outputs": self.outputs, "note": self.note}


@dataclass
class StitchedForward:
    graph: SimGraph
    scale: int | None
    signature: tuple[str, ...]
    boundaries: list[Boundary]
    external_inputs: list[str]
    tied_weights: list[str]
    fragment_nodes: list[int]
    num_fx_nodes: int

    def stats(self) -> dict[str, Any]:
        per_call = self.fragment_nodes
        kinds = Counter(b.kind for b in self.boundaries)
        return {
            "scale": self.scale,
            "num_calls": len(self.signature),
            "num_distinct_fragments": len(set(self.signature)),
            "num_fx_nodes": self.num_fx_nodes,
            "fragment_nodes_total": sum(per_call),
            "calls_with_zero_nodes": sum(1 for n in per_call if n == 0),
            "stitched_nodes": len(self.graph.nodes),
            "stitched_edges": len(self.graph.edges),
            "boundaries": dict(sorted(kinds.items())),
            "unrecovered_boundaries": [b.to_dict() for b in self.boundaries if b.kind != "attention"],
            "external_inputs": len(self.external_inputs),
            "tied_weights": sorted(set(self.tied_weights)),
        }


# --------------------------------------------------------------------------- #
# Forward splitting                                                           #
# --------------------------------------------------------------------------- #
def split_forwards(
    calls: Sequence[FragmentCall], frame_of: Mapping[str, int | None]
) -> list[list[FragmentCall]]:
    """Split a flat call sequence into forwards (heuristic, without explicit boundaries).

    The compiled frame (code object) of the first call is the forward's entry
    frame; every call of a fragment of that frame starts a new forward.  Each
    recompilation of a frame (one per static batch size) is a different
    fragment of the same frame.  Fragments without a known frame are keyed by
    their own id.
    """
    if not calls:
        return []

    def frame(fid: str) -> Any:
        f = frame_of.get(fid)
        return f if f is not None else ("fragment", fid)

    root = frame(calls[0].fragment_id)
    out: list[list[FragmentCall]] = []
    for call in calls:
        if not out or frame(call.fragment_id) == root:
            out.append([])
        out[-1].append(call)
    return out


def forward_scale(specs: Mapping[str, FragmentSpec], calls: Sequence[FragmentCall]) -> int | None:
    """Token count of a forward: leading dim of the first activation tensor it reads."""
    for call in calls:
        spec = specs.get(call.fragment_id)
        if spec is None:
            continue
        for ph, ref in zip(spec.placeholders, call.inputs, strict=False):
            if ph.kind == "activation" and ref is not None and ref.shape:
                return int(ref.shape[0])
    return None


# --------------------------------------------------------------------------- #
# Stitching one forward                                                       #
# --------------------------------------------------------------------------- #
@dataclass
class _Value:
    node: str | None  # producing stitched node id, None = external / unknown producer
    call: int  # call index that returned (or wrote) the value


def _consumed_outputs(specs: Mapping[str, FragmentSpec], calls: Sequence[FragmentCall]) -> set[tuple[int, int]]:
    """``(call, output)`` pairs some later fragment reads (by tensor identity)."""
    consumed: set[tuple[int, int]] = set()
    last: dict[str, tuple[int, int]] = {}
    for i, call in enumerate(calls):
        spec = specs[call.fragment_id]
        for ph, ref in zip(spec.placeholders, call.inputs, strict=False):
            if ph.kind != "activation" or ref is None:
                continue
            hit = last.get(ref.key) or (last.get(f"alias:{ref.alias}") if ref.alias is not None else None)
            if hit is not None:
                consumed.add(hit)
        for j, ref in enumerate(_call_outputs(spec, call)):
            if ref is not None:
                last[ref.key] = (i, j)
                if ref.alias is not None:
                    last[f"alias:{ref.alias}"] = (i, j)
    return consumed


def _call_outputs(spec: FragmentSpec, call: FragmentCall) -> list[TensorRef | None]:
    """Runtime identity of every spec output, padded to ``len(spec.outputs)``."""
    out = list(call.outputs[: len(spec.outputs)])
    return out + [None] * (len(spec.outputs) - len(out))


def _unique(pairs: list[tuple[TensorRef, str | None]]) -> list[tuple[TensorRef, str | None]]:
    seen: set[str] = set()
    out = []
    for ref, prod in pairs:
        if ref.key not in seen:
            seen.add(ref.key)
            out.append((ref, prod))
    return out


def _flat(ref: TensorRef, tokens: int) -> list[int]:
    """``[tokens, a, b, ...]`` -> ``[tokens, a*b*...]``."""
    width = 1
    for d in ref.shape[1:]:
        width *= int(d)
    return [tokens, width]


_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ARITH = re.compile(r"[0-9+\-*/%() ]+")


def _eval_int(expr: str) -> int | None:
    """Value of an integer arithmetic expression (``+ - * // %`` and parentheses), else ``None``."""
    import ast

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    def ev(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        if isinstance(node, ast.BinOp):
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.FloorDiv) and b:
                return a // b
            if isinstance(node.op, ast.Div) and b and a % b == 0:
                return a // b
            if isinstance(node.op, ast.Mod) and b:
                return a % b
        raise ValueError(expr)

    try:
        return ev(tree)
    except (ValueError, RecursionError):
        return None


def bind_value(value: Any, binding: Mapping[str, int]) -> Any:
    """``value`` with the symbols of ``binding`` substituted; fully bound expressions become ints."""
    if not isinstance(value, str) or not binding:
        return value
    if value in binding:
        return binding[value]
    names = set(_IDENT.findall(value))
    if not names or not names & set(binding):
        return value
    text = _IDENT.sub(lambda m: str(binding.get(m.group(0), m.group(0))), value)
    if _ARITH.fullmatch(text):
        result = _eval_int(text)
        if result is not None:
            return result
    return text


def call_symbol_binding(spec: FragmentSpec, call: FragmentCall) -> dict[str, int]:
    """Dynamo symbols of a dynamic-shape fragment bound to this call's concrete sizes.

    A symbolic dimension of a node input fed by tensor placeholder ``p`` takes
    the size of the same dimension of the tensor passed as argument ``p``.
    Conflicting observations leave the symbol unbound.
    """
    binding: dict[str, int] = {}
    conflicts: set[str] = set()
    metas = {n.node_id: {t.name: t for t in n.inputs} for n in spec.graph.nodes}
    for node_id, pairs in spec.node_inputs.items():
        by_name = metas.get(node_id, {})
        for p, tensor in pairs:
            meta = by_name.get(tensor)
            ref = call.inputs[p] if p < len(call.inputs) else None
            if meta is None or ref is None or len(meta.shape) != len(ref.shape):
                continue
            for dim, size in zip(meta.shape, ref.shape, strict=True):
                if isinstance(dim, str) and _IDENT.fullmatch(dim):
                    if binding.get(dim, size) != size:
                        conflicts.add(dim)
                    binding[dim] = size
    for name in conflicts:
        binding.pop(name, None)
    return binding


def _bind_node(node: SimNode, binding: Mapping[str, int]) -> None:
    if not binding:
        return
    for t in [*node.inputs, *node.weights, *node.outputs]:
        t.shape = [bind_value(d, binding) for d in t.shape]
    for key, value in list(node.attributes.items()):
        node.attributes[key] = bind_value(value, binding)


class _Stitcher:
    def __init__(self, specs: Mapping[str, FragmentSpec], calls: Sequence[FragmentCall], graph_id: str,
                 model_name: str, source_frontend: str) -> None:
        self.specs = specs
        self.calls = list(calls)
        self.graph = SimGraph(graph_id=graph_id, model_name=model_name or graph_id, source_frontend=source_frontend)
        self.values: dict[str, _Value] = {}
        self.aliases: dict[str, _Value] = {}
        self.weight_owner: dict[str, str] = {}
        self.weight_names: dict[str, dict[str, str]] = {}
        self.boundaries: list[Boundary] = []
        self.boundary_ids: set[str] = set()
        self.external: list[str] = []
        self.tied: list[str] = []
        self.fragment_nodes: list[int] = []
        self._edges: set[tuple[str, str, str | None]] = set()
        self._consumed = _consumed_outputs(specs, self.calls)
        self.tokens = forward_scale(specs, self.calls)
        #: (ref, producer) of outputs no later fragment reads, since the last boundary.
        self.pending: list[tuple[TensorRef, str | None]] = []
        #: every (ref, producer) seen since the last boundary (for key/value lookup).
        self.window: list[tuple[TensorRef, str | None]] = []

    # ------------------------------------------------------------- helpers
    def _edge(self, src: str | None, dst: str, tensor_name: str | None = None) -> None:
        if src is None or src == dst or (src, dst, tensor_name) in self._edges:
            return
        self._edges.add((src, dst, tensor_name))
        self.graph.edges.append(SimEdge(src=src, dst=dst, tensor_name=tensor_name))

    # ---------------------------------------------------------- boundaries
    def _boundary(self, i: int, outs: list[TensorRef]) -> str:
        node_id = f"graph_break_{len(self.boundaries)}"
        node, kind, note, used = self._attention_node(node_id, outs)
        if node is None:
            node = SimNode(
                node_id=node_id,
                op_type=OpType.CUSTOM,
                name=node_id,
                inputs=[r.meta(f"{node_id}.in{k}") for k, (r, _) in enumerate(self.pending)],
                outputs=[r.meta(f"{node_id}.out{k}") for k, r in enumerate(outs)],
                compute_dtype=next((r.dtype for r in outs if r.is_float), "bf16"),
                attributes={"source_op": BOUNDARY_OPAQUE_OP, "graph_break": True, "unrecovered": True},
            )
            kind = "opaque"
            used = [(p, f"{node_id}.in{k}") for k, (_, p) in enumerate(self.pending)]
        self.graph.nodes.append(node)
        self.boundary_ids.add(node_id)
        for producer, tensor in used:
            self._edge(producer, node_id, tensor)
        self.boundaries.append(Boundary(
            node_id=node_id, kind=kind, before_call=i,
            inputs=[list(r.shape) for r, _ in self.pending], outputs=[list(r.shape) for r in outs], note=note,
        ))
        self.pending = []
        self.window = []
        return node_id

    def _attention_node(
        self, node_id: str, outs: list[TensorRef]
    ) -> tuple[SimNode | None, str, str, list[tuple[str | None, str]]]:
        out = next((r for r in outs if r.is_float and r.rank >= 2), None)
        if out is None:
            return None, "", "no floating [tokens, ...] output", []
        tokens = out.shape[0]
        # The previous boundary's own result (re-read by the next fragment) is not
        # an operand of this one.
        def fresh(pairs: list[tuple[TensorRef, str | None]]) -> list[tuple[TensorRef, str | None]]:
            return [(r, p) for r, p in pairs if r.is_float and p not in self.boundary_ids]

        pending = fresh(self.pending)
        window = fresh(self.window)

        def is_query(r: TensorRef) -> bool:
            return r.rank == 3 and r.shape[0] == tokens

        def is_cache(r: TensorRef) -> bool:
            return r.rank >= 3 and (r.rank >= 4 or r.shape[0] != tokens)

        # Values only the untraced code read (pending) win over everything seen since
        # the previous boundary (window): the latter also holds e.g. the KV pool views.
        query = self._pick_query([*pending, *window], out, is_query)
        if query is None:
            return None, "", "no [tokens, heads, head_dim] query among the boundary inputs", []
        q, q_prod = query
        caches = _unique([(r, p) for r, p in pending if r.key != q.key and is_cache(r)])
        if not caches:
            caches = _unique([(r, p) for r, p in window if r.key != q.key and is_cache(r) and r.rank >= 4])
        q_heads, head_dim = int(q.shape[1]), int(q.shape[2])
        if out.rank == 3:
            v_head_dim = int(out.shape[2])
        else:
            width = int(out.shape[-1])
            if width % q_heads:
                return None, "", f"output width {width} not divisible by {q_heads} query heads", []
            v_head_dim = width // q_heads
        in_step = self._in_step_kv(q, window, tokens, head_dim, v_head_dim)
        kv_heads, note = self._kv_heads(q_heads, head_dim, caches, in_step)
        if not caches and not in_step:
            return None, "", "query without KV cache or in-step key/value", []
        kind = classify_attention(q_heads, kv_heads, head_dim, v_head_dim)
        attrs: dict[str, Any] = {
            "source_op": BOUNDARY_ATTENTION_OP,
            "graph_break": True,
            "num_q_heads": q_heads,
            "num_kv_heads": kv_heads,
            "head_dim": head_dim,
            "v_head_dim": v_head_dim,
            "attention_kind": kind,
        }
        if kind == "mla":
            attrs["kv_lora_rank"] = v_head_dim
            attrs["qk_rope_head_dim"] = head_dim - v_head_dim
            attrs.pop("head_dim")
        inputs = [q.meta(f"{node_id}.q", _flat(q, tokens))]
        used: list[tuple[str | None, str]] = [(q_prod, f"{node_id}.q")]
        for tag, (ref, prod) in zip(("k", "v"), [kv for kv in in_step if kv[0].shape[1] == kv_heads], strict=False):
            inputs.append(ref.meta(f"{node_id}.{tag}", _flat(ref, tokens)))
            used.append((prod, f"{node_id}.{tag}"))
        cache_dtype = (caches[0][0] if caches else q).dtype
        cache_bytes = (caches[0][0] if caches else q).bytes_per_elem
        widths = [kv_heads * head_dim] + ([kv_heads * v_head_dim] if len(caches) != 1 else [])
        for tag, width in zip(("k_cache", "v_cache"), widths, strict=False):
            inputs.append(TensorMeta(name=f"{node_id}.{tag}", shape=[BATCH_SYMBOL, CONTEXT_SYMBOL, width],
                                     dtype=cache_dtype, bytes_per_elem=cache_bytes))
        used.extend((p, f"{node_id}.k_cache") for _, p in caches)
        node = SimNode(
            node_id=node_id,
            op_type=OpType.ATTENTION,
            name=node_id,
            inputs=inputs,
            outputs=[out.meta(f"{node_id}.out", _flat(out, tokens))],
            compute_dtype=q.dtype,
            attributes=attrs,
        )
        return node, "attention", note, used

    @staticmethod
    def _pick_query(candidates: list[tuple[TensorRef, str | None]], out: TensorRef,
                    is_query: Any) -> tuple[TensorRef, str | None] | None:
        """The query: a ``[tokens, heads, dim]`` operand whose heads match the output.

        Prefer pending (only-untraced-code-read) operands, then the most heads
        (query heads >= KV heads); ties go to the most recent value.
        """
        def fits(r: TensorRef) -> bool:
            if out.rank == 3:
                return r.shape[1] == out.shape[1]
            return int(out.shape[-1]) % int(r.shape[1]) == 0

        ranked = [(idx, r, p) for idx, (r, p) in enumerate(candidates) if is_query(r) and fits(r)]
        if not ranked:
            return None
        _, r, p = max(ranked, key=lambda x: (int(x[1].shape[1]), -x[0]))
        return r, p

    @staticmethod
    def _in_step_kv(q: TensorRef, window: list[tuple[TensorRef, str | None]], tokens: int, head_dim: int,
                    v_head_dim: int) -> list[tuple[TensorRef, str | None]]:
        """In-step ``[tokens, kv_heads, dim]`` key / value tensors seen since the previous boundary."""
        seen: set[str] = set()
        out: list[tuple[TensorRef, str | None]] = []
        for ref, prod in window:
            if ref.key in seen or ref.key == q.key or not ref.is_float or ref.rank != 3:
                continue
            if ref.shape[0] == tokens and ref.shape[2] in (head_dim, v_head_dim):
                seen.add(ref.key)
                out.append((ref, prod))
        return out

    @staticmethod
    def _kv_heads(q_heads: int, head_dim: int, caches: list[tuple[TensorRef, str | None]],
                  in_step: list[tuple[TensorRef, str | None]]) -> tuple[int, str]:
        cache_axes = {int(d) for r, _ in caches for d in r.shape[1:-1]}
        observed = [int(r.shape[1]) for r, _ in in_step if q_heads % int(r.shape[1]) == 0]
        for h in observed:
            if not caches or h in cache_axes:
                return h, "kv heads from the in-step key"
        dividing = sorted(d for d in cache_axes if d <= q_heads and q_heads % d == 0)
        if dividing:
            return dividing[0], "kv heads inferred from a KV-cache axis dividing the query heads"
        return q_heads, "kv heads unknown: assumed equal to query heads"

    # --------------------------------------------------------------- main
    def _weight_name(self, key: str, identity: str) -> str:
        """Graph-unique weight name.

        Fragment weight keys are relative to the compiled frame's module
        (every decoder layer reads ``qkv_proj.weight``); different tensors
        under one key get ``key@1``, ``key@2`` ... in execution order.
        """
        named = self.weight_names.setdefault(key, {})
        if identity not in named:
            named[identity] = key if not named else f"{key}@{len(named)}"
        return named[identity]

    def _find(self, ref: TensorRef) -> _Value | None:
        """Producer of ``ref``: same view first, else another view of the same memory."""
        value = self.values.get(ref.key)
        if value is None and ref.alias is not None:
            value = self.aliases.get(ref.alias)
        return value

    def _store(self, ref: TensorRef, value: _Value) -> None:
        self.values[ref.key] = value
        if ref.alias is not None:
            self.aliases[ref.alias] = value

    def _float_pending(self) -> bool:
        return any(r.is_float for r, _ in self.pending)

    def run(self) -> None:
        for i, call in enumerate(self.calls):
            spec = self.specs[call.fragment_id]
            tokens = self.tokens
            unknown: list[int] = []
            resolved: dict[int, str | None] = {}
            for p, ph in enumerate(spec.placeholders):
                ref = call.inputs[p] if p < len(call.inputs) else None
                if ph.kind != "activation" or ref is None:
                    continue
                value = self._find(ref)
                stale = value is not None and ph.stack and value.call != i - 1
                if value is not None and not (stale and self._float_pending()):
                    resolved[p] = value.node
                    continue
                from_untraced = ref.is_float and bool(ref.shape) and (
                    ph.stack or (ph.local and self._float_pending() and ref.shape[0] == tokens))
                if from_untraced:
                    unknown.append(p)
                else:
                    resolved[p] = None
                    self.external.append(f"{call.fragment_id}:{ph.name}")
                    self._store(ref, _Value(None, i))
            if unknown:
                outs = [r for p in unknown if (r := call.inputs[p]) is not None]
                boundary = self._boundary(i, outs)
                for p in unknown:
                    ref = call.inputs[p]
                    if ref is not None:
                        self._store(ref, _Value(boundary, i - 1))
                    resolved[p] = boundary
            self._emit(i, call, spec, resolved)

    def _emit(self, i: int, call: FragmentCall, spec: FragmentSpec, resolved: dict[int, str | None]) -> None:
        prefix = f"c{i}"
        windex = spec.weight_index()
        binding = call_symbol_binding(spec, call)
        ids = {n.node_id: f"{prefix}.{n.node_id}" for n in spec.graph.nodes}
        keep = {w.name for n in spec.graph.nodes for w in n.weights} | set(windex)

        def local(name: str | None) -> str | None:
            # Activation tensor names are per call (unique graph-wide); weight keys are kept.
            return name if name is None or name in keep else f"{prefix}.{name}"

        for src in spec.graph.nodes:
            node = SimNode.from_dict(src.to_dict())
            node.node_id = node.name = ids[src.node_id]
            node.layer_group_id = None
            _bind_node(node, binding)
            for t in [*node.inputs, *node.outputs]:
                t.name = local(t.name) or t.name
            kept: list[TensorMeta] = []
            for w in node.weights:
                p = windex.get(w.name)
                ref = call.inputs[p] if p is not None and p < len(call.inputs) else None
                key = ref.key if ref is not None else f"{call.fragment_id}:{w.name}"
                w.name = self._weight_name(w.name, key)
                owner = self.weight_owner.get(key)
                if owner is None:
                    self.weight_owner[key] = node.node_id
                    kept.append(w)
                else:
                    node.inputs.append(w)
                    tied = list(node.attributes.get("tied_weights") or [])
                    node.attributes["tied_weights"] = sorted({*tied, w.name})
                    self.tied.append(w.name)
            node.weights = kept
            self.graph.nodes.append(node)
            for p, tensor in spec.node_inputs.get(src.node_id, []):
                self._edge(resolved.get(p), node.node_id, local(tensor))
        self.fragment_nodes.append(len(spec.graph.nodes))
        for e in spec.graph.edges:
            if e.src in ids and e.dst in ids:
                self._edge(ids[e.src], ids[e.dst], local(e.tensor_name))
        for p, ref in enumerate(call.inputs):
            if ref is not None and p < len(spec.placeholders) and spec.placeholders[p].kind == "activation":
                self.window.append((ref, resolved.get(p)))
        for j, (o, ref) in enumerate(zip(spec.outputs, _call_outputs(spec, call), strict=False)):
            if ref is None:
                continue
            if o.nodes and o.nodes[-1] in ids:
                producer: str | None = ids[o.nodes[-1]]
            elif o.passthrough:
                producer = resolved.get(o.passthrough[0])
            else:
                producer = None
            self._store(ref, _Value(producer, i))
            self.window.append((ref, producer))
            if (i, j) not in self._consumed:
                self.pending.append((ref, producer))


def stitch_forward(
    specs: Mapping[str, FragmentSpec],
    calls: Sequence[FragmentCall],
    *,
    graph_id: str = "stitched",
    model_name: str = "",
    source_frontend: str,
) -> StitchedForward:
    """Stitch the fragment calls of one forward into one flat SimGraph (see module docstring)."""
    missing = sorted({c.fragment_id for c in calls} - set(specs))
    if missing:
        raise KeyError(f"calls reference unknown fragments: {missing}")
    st = _Stitcher(specs, calls, graph_id, model_name, source_frontend)
    st.run()
    errors = st.graph.validate()
    if errors:
        raise ValueError("stitched graph is invalid: " + "; ".join(errors[:3]))
    return StitchedForward(
        graph=st.graph,
        scale=forward_scale(specs, calls),
        signature=tuple(c.fragment_id for c in calls),
        boundaries=st.boundaries,
        external_inputs=st.external,
        tied_weights=st.tied,
        fragment_nodes=st.fragment_nodes,
        num_fx_nodes=sum(specs[c.fragment_id].num_fx_nodes for c in calls),
    )


# --------------------------------------------------------------------------- #
# Symbolic shapes across batch sizes                                          #
# --------------------------------------------------------------------------- #
def _structure(graph: SimGraph) -> tuple[Any, ...]:
    return tuple(
        (n.op_type.value, len(n.inputs), len(n.weights), len(n.outputs),
         tuple(len(t.shape) for t in [*n.inputs, *n.weights, *n.outputs]))
        for n in graph.nodes
    )


def _scaled(values: Sequence[Any], scales: Sequence[int], symbol: str) -> Any:
    """Symbolic form of a per-variant value list, or ``None`` if it is not ``k * scale``."""
    if any(isinstance(v, bool) or not isinstance(v, int) for v in values) or len(set(values)) < 2:
        return None
    if any(s <= 0 or v % s for v, s in zip(values, scales, strict=True)):
        return None
    ratios = {v // s for v, s in zip(values, scales, strict=True)}
    if len(ratios) != 1:
        return None
    k = ratios.pop()
    if k == 0:
        return None
    return symbol if k == 1 else f"{k}*({symbol})"


def symbolize_variants(
    variants: Mapping[int, SimGraph], *, symbol: str = TOKEN_SYMBOL
) -> tuple[SimGraph, list[str]]:
    """Merge structurally identical graphs captured at different token counts.

    Every integer dimension / attribute equal to ``k * scale`` in all variants
    becomes ``symbol`` (``k == 1``) or ``"k*(symbol)"``.  Values that vary
    otherwise keep the largest variant's value and produce a warning.  Needs
    at least two distinct scales; with one, the graph is returned unchanged.
    """
    if not variants:
        raise ValueError("no variants")
    scales = sorted(variants)
    base = SimGraph.from_dict(variants[scales[-1]].to_dict())
    warnings: list[str] = []
    if len(scales) < 2:
        warnings.append(f"only one compiled size ({scales[0]}): shapes stay concrete")
        return base, warnings
    graphs = [variants[s] for s in scales]
    ref = _structure(graphs[-1])
    if any(_structure(g) != ref for g in graphs):
        warnings.append("variants differ structurally: shapes stay concrete (largest size kept)")
        return base, warnings
    varying: Counter[str] = Counter()
    for idx, node in enumerate(base.nodes):
        peers = [g.nodes[idx] for g in graphs]
        for attr in ("inputs", "weights", "outputs"):
            for t_idx, tensor in enumerate(getattr(node, attr)):
                for d_idx in range(len(tensor.shape)):
                    values = [getattr(p, attr)[t_idx].shape[d_idx] for p in peers]
                    sym = _scaled(values, scales, symbol)
                    if sym is not None:
                        tensor.shape[d_idx] = sym
                    elif len({str(v) for v in values}) > 1:
                        varying[f"{node.op_type.value}.{attr}"] += 1
        for key, value in list(node.attributes.items()):
            values = [p.attributes.get(key) for p in peers]
            sym = _scaled(values, scales, symbol)
            if sym is not None:
                node.attributes[key] = sym
            elif isinstance(value, (int, float)) and len({str(v) for v in values}) > 1:
                varying[f"{node.op_type.value}.attributes.{key}"] += 1
    for where, count in sorted(varying.items()):
        warnings.append(f"{count} value(s) in {where} vary across sizes but not as k*tokens; largest kept")
    return base, warnings


def _rebind_expr(value: Any, old: str, new: str) -> Any:
    if not isinstance(value, str):
        return value
    if value == old:
        return new
    return value.replace(f"({old})", f"({new})")


def rebind_lm_head_rows(
    graph: SimGraph, *, token_symbol: str = TOKEN_SYMBOL, batch_symbol: str = BATCH_SYMBOL,
    inputs: bool = True,
) -> int:
    """``lm_head`` projects one row per sequence (the sampled position), not every token.

    In a decode capture tokens and sequences coincide, so the shapes cannot
    tell them apart; serving runtimes prune hidden states before the
    vocabulary projection.  With ``inputs=False`` (a graph built from prefill
    forwards, whose ``lm_head`` may receive every token's hidden state and
    prune inside) only outputs and attributes are rebound.  Returns the number
    of rewritten nodes.
    """
    count = 0
    for node in graph.nodes:
        if node.op_type is not OpType.LM_HEAD:
            continue
        for t in [*(node.inputs if inputs else ()), *node.outputs]:
            t.shape = [_rebind_expr(d, token_symbol, batch_symbol) for d in t.shape]
        for key, value in list(node.attributes.items()):
            node.attributes[key] = _rebind_expr(value, token_symbol, batch_symbol)
        count += 1
    return count


def symbolize_lm_head_rows(
    graph: SimGraph, variants: Sequence[SimGraph], *, symbol: str = BATCH_SYMBOL
) -> int:
    """Symbolize ``lm_head`` values proportional to its row count (sequences) across variants.

    ``graph`` is structurally identical to every graph of ``variants`` (see
    :func:`symbolize_variants`).  In prefill forwards the number of sampled
    rows differs from the token count, so values ``k * rows`` (output rows,
    FLOPs) stay concrete after token symbolization; they become ``symbol``
    (``k == 1``) or ``"k*(symbol)"``.  Returns the number of values rewritten.
    """
    if len(variants) < 2 or any(len(v.nodes) != len(graph.nodes) for v in variants):
        return 0
    count = 0
    for idx, node in enumerate(graph.nodes):
        if node.op_type is not OpType.LM_HEAD:
            continue
        peers = [v.nodes[idx] for v in variants]
        rows = [_logit_rows(p) for p in peers]
        if any(r is None for r in rows):
            continue
        scales = [int(r) for r in rows if r is not None]
        for attr in ("inputs", "outputs"):
            for t_idx, tensor in enumerate(getattr(node, attr)):
                for d_idx, dim in enumerate(tensor.shape):
                    if not isinstance(dim, int):
                        continue
                    values = [getattr(p, attr)[t_idx].shape[d_idx] for p in peers]
                    sym = _scaled(values, scales, symbol)
                    if sym is not None:
                        tensor.shape[d_idx] = sym
                        count += 1
        for key, value in list(node.attributes.items()):
            if not isinstance(value, int) or isinstance(value, bool):
                continue
            sym = _scaled([p.attributes.get(key) for p in peers], scales, symbol)
            if sym is not None:
                node.attributes[key] = sym
                count += 1
    return count


def _used_symbols(graph: SimGraph) -> dict[str, str]:
    """Symbols referenced by tensor shapes or string attributes, among the step symbols."""
    known = {BATCH_SYMBOL, "S_new", CONTEXT_SYMBOL}
    names: set[str] = set()
    for n in graph.nodes:
        texts = [d for t in [*n.inputs, *n.weights, *n.outputs] for d in t.shape if isinstance(d, str)]
        texts += [v for v in n.attributes.values() if isinstance(v, str)]
        for text in texts:
            names.update(x for x in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text) if x in known)
    return {k: k for k in sorted(names)}


# --------------------------------------------------------------------------- #
# Phase of a forward                                                          #
# --------------------------------------------------------------------------- #
PHASES = ("prefill", "decode", "unknown")


def _logit_rows(node: SimNode) -> int | None:
    tensors = node.outputs or node.inputs
    if not tensors or not tensors[0].shape:
        return None
    first = tensors[0].shape[0]
    return first if isinstance(first, int) and not isinstance(first, bool) else None


def lm_head_rows(graph: SimGraph) -> list[int]:
    """Concrete row counts of the ``lm_head`` outputs: positions whose logits are computed.

    The output is used, not the input: a vocabulary projection may receive
    every token's hidden state and select the sampled positions itself.
    """
    rows = (_logit_rows(n) for n in graph.nodes if n.op_type is OpType.LM_HEAD)
    return [r for r in rows if r is not None]


def forward_phase(graph: SimGraph, scale: int | None, *, decode_max_tokens: int | None = None) -> str:
    """``prefill``, ``decode`` or ``unknown`` for one stitched (concrete) forward of ``scale`` tokens.

    Serving runtimes compute logits for one position per sequence, so a
    forward whose ``lm_head`` sees fewer rows than tokens processes several
    tokens of some sequence: ``prefill`` (an extend step; it may also carry
    decode tokens when the runtime mixes them).  Equal counts mean one token
    per sequence: ``decode``.  When the captured graph has no ``lm_head``
    (logits computed outside the compiled forward), ``decode_max_tokens`` --
    the most sequences the workload decodes at once -- separates the two;
    without it the phase is ``unknown``.
    """
    if scale is None:
        return "unknown"
    rows = lm_head_rows(graph)
    if rows:
        return "prefill" if max(rows) < scale else "decode"
    if decode_max_tokens is not None:
        return "decode" if scale <= decode_max_tokens else "prefill"
    return "unknown"


# --------------------------------------------------------------------------- #
# Model graph                                                                 #
# --------------------------------------------------------------------------- #
@dataclass
class ModelGraphResult:
    graph: SimGraph | None
    unfolded: SimGraph | None
    report: dict[str, Any]


def build_model_graph(
    specs: Mapping[str, FragmentSpec],
    forwards: Iterable[Sequence[FragmentCall]],
    *,
    graph_id: str = "online_model",
    model_name: str = "",
    source_frontend: str,
    fold: bool = True,
    fold_min_block_size: int = 4,
    decode_max_tokens: int | None = None,
) -> ModelGraphResult:
    """Stitch, symbolize and fold a capture into one model graph plus a report.

    Each distinct fragment sequence is stitched once.  Stitched forwards are
    grouped by structure; the group with the most compiled sizes is the model
    graph (its sizes are symbolized), the others are listed in the report.
    Every forward is labelled with its phase (:func:`forward_phase`, see
    ``decode_max_tokens``); ``phases`` lists the token counts seen per phase and
    ``model_graph_phases`` the phases the model graph was built from.
    """
    report: dict[str, Any] = {"forwards": [], "errors": [], "warnings": []}
    stitched: dict[tuple[Any, ...], StitchedForward] = {}
    for calls in forwards:
        # Dynamo may reuse one (dynamic-shape) fragment for several sizes: key by size too.
        sig = (forward_scale(specs, calls), *(c.fragment_id for c in calls))
        if not calls or sig in stitched:
            continue
        try:
            stitched[sig] = stitch_forward(specs, calls, graph_id=graph_id, model_name=model_name,
                                           source_frontend=source_frontend)
        except Exception as exc:  # noqa: BLE001 - a bad forward must not hide the others
            report["errors"].append(f"forward of {len(calls)} calls: {type(exc).__name__}: {exc}")
    phase_of = {sig: forward_phase(s.graph, s.scale, decode_max_tokens=decode_max_tokens)
                for sig, s in stitched.items()}
    report["forwards"] = [{**s.stats(), "phase": phase_of[sig]} for sig, s in stitched.items()]
    phases: dict[str, set[int]] = {}
    for sig, s in stitched.items():
        if s.scale is not None:
            phases.setdefault(phase_of[sig], set()).add(s.scale)
    report["phases"] = {k: sorted(v) for k, v in sorted(phases.items())}
    groups: dict[tuple[Any, ...], dict[int, StitchedForward]] = {}
    group_phases: dict[tuple[Any, ...], set[str]] = {}
    for sig, s in stitched.items():
        if s.scale is None:
            continue
        key = _structure(s.graph)
        groups.setdefault(key, {}).setdefault(s.scale, s)
        group_phases.setdefault(key, set()).add(phase_of[sig])
    if not groups:
        report["errors"].append("no stitchable forward recorded")
        return ModelGraphResult(None, None, report)
    ranked = sorted(groups.values(), key=lambda g: (len(g), max(len(s.graph.nodes) for s in g.values())), reverse=True)
    main = ranked[0]
    main_key = next(k for k, g in groups.items() if g is main)
    report["model_graph_phases"] = sorted(group_phases[main_key])
    report["other_structures"] = [sorted(g) for g in ranked[1:]]
    report["other_structure_phases"] = [
        sorted(group_phases[k]) for g in ranked[1:] for k, v in groups.items() if v is g
    ]
    report["compiled_token_counts"] = sorted(main)
    graph, warnings = symbolize_variants({k: s.graph for k, s in main.items()})
    report["warnings"].extend(warnings)
    report["lm_head_values_symbolized"] = symbolize_lm_head_rows(graph, [main[k].graph for k in sorted(main)])
    report["lm_head_rows_rebound"] = rebind_lm_head_rows(
        graph, inputs="prefill" not in report["model_graph_phases"])
    graph.graph_id = graph_id
    graph.model_name = model_name or graph_id
    graph.symbolic_dims = _used_symbols(graph)
    errors = graph.validate()
    if errors:
        report["errors"].append("model graph invalid: " + "; ".join(errors[:3]))
        return ModelGraphResult(None, None, report)
    unfolded = graph
    folded = graph
    if fold:
        try:
            folded = fold_repeated_blocks(graph, min_block_size=fold_min_block_size, stage="decoder")
        except Exception as exc:  # noqa: BLE001
            report["warnings"].append(f"layer folding failed: {type(exc).__name__}: {exc}")
    report["layer_groups"] = [g.to_dict() for g in folded.layer_groups]
    report["summary"] = graph_summary(folded)
    return ModelGraphResult(folded, unfolded, report)


# --------------------------------------------------------------------------- #
# Summaries / comparison                                                      #
# --------------------------------------------------------------------------- #
def _weight_bytes(graph: SimGraph) -> float:
    total = 0.0
    for n in graph.nodes:
        rep = graph.effective_repeat(n)
        total += rep * sum(float(w.nbytes()) for w in n.weights)
    return total


def graph_summary(graph: SimGraph) -> dict[str, Any]:
    """Structure summary used to compare captures: per-layer op histogram, weights, repeat."""
    groups = []
    for g in graph.layer_groups:
        members = [n for n in graph.nodes if n.layer_group_id == g.group_id]
        groups.append({
            "group_id": g.group_id,
            "repeat": g.repeat,
            "nodes_per_repeat": len(members),
            "op_counts": dict(sorted(Counter(n.op_type.value for n in members).items())),
        })
    outside = Counter(n.op_type.value for n in graph.nodes if n.layer_group_id is None)
    expanded: Counter[str] = Counter()
    for n in graph.nodes:
        expanded[n.op_type.value] += graph.effective_repeat(n)
    attention = sorted({
        (n.attributes.get("attention_kind"), n.attributes.get("num_q_heads"), n.attributes.get("num_kv_heads"),
         n.attributes.get("head_dim"))
        for n in graph.nodes if n.op_type is OpType.ATTENTION
    }, key=str)
    largest = max(graph.layer_groups, key=lambda g: g.repeat, default=None)
    return {
        "num_nodes": len(graph.nodes),
        "layer_groups": groups,
        "max_repeat": largest.repeat if largest is not None else 1,
        "ungrouped_op_counts": dict(sorted(outside.items())),
        "op_counts_expanded": dict(sorted(expanded.items())),
        "weight_bytes": _weight_bytes(graph),
        "symbolic_dims": sorted(graph.symbolic_dims),
        "attention": [list(a) for a in attention],
    }


def compare_summaries(online: Mapping[str, Any], offline: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Row-wise comparison of two :func:`graph_summary` results."""

    def per_layer(s: Mapping[str, Any]) -> dict[str, int]:
        groups = s.get("layer_groups") or []
        if not groups:
            return {}
        return dict(max(groups, key=lambda g: g["repeat"])["op_counts"])

    rows = [
        {"metric": "layer repeat", "online": online.get("max_repeat"), "offline": offline.get("max_repeat")},
        {"metric": "weight bytes", "online": online.get("weight_bytes"), "offline": offline.get("weight_bytes")},
        {"metric": "symbolic dims", "online": online.get("symbolic_dims"), "offline": offline.get("symbolic_dims")},
        {"metric": "attention (kind, q, kv, head_dim)", "online": online.get("attention"),
         "offline": offline.get("attention")},
    ]
    on, off = per_layer(online), per_layer(offline)
    for op in sorted(set(on) | set(off)):
        rows.append({"metric": f"per layer: {op}", "online": on.get(op, 0), "offline": off.get(op, 0)})
    on_out, off_out = online.get("ungrouped_op_counts") or {}, offline.get("ungrouped_op_counts") or {}
    for op in sorted(set(on_out) | set(off_out)):
        rows.append({"metric": f"outside layers: {op}", "online": on_out.get(op, 0), "offline": off_out.get(op, 0)})
    for row in rows:
        row["match"] = row["online"] == row["offline"]
    return rows


__all__ = [
    "BOUNDARY_ATTENTION_OP",
    "BOUNDARY_OPAQUE_OP",
    "Boundary",
    "FragmentCall",
    "FragmentSpec",
    "ModelGraphResult",
    "OutputSpec",
    "PHASES",
    "PLACEHOLDER_KINDS",
    "PlaceholderSpec",
    "StitchedForward",
    "TOKEN_SYMBOL",
    "TensorRef",
    "bind_value",
    "build_model_graph",
    "call_symbol_binding",
    "compare_summaries",
    "forward_phase",
    "forward_scale",
    "graph_summary",
    "is_stack_source",
    "lm_head_rows",
    "rebind_lm_head_rows",
    "split_forwards",
    "stitch_forward",
    "symbolize_lm_head_rows",
    "symbolize_variants",
]
