"""Structural Layer-Template Folding for flat captured SimGraphs (Milestone M2-02).

Pure standard library.  Repeated blocks are detected by **structural hashing**:
each node is reduced to a signature of its canonical op type, compute dtype,
structural attributes, and input / weight / output ``(shape, dtype, quant)``
tuples.  Tensor and module *names* never take part, so ``layers.3.mlp`` and
``blocks.7.ffn`` fold identically if they are structurally equal.

A candidate fold is a contiguous run (in topological order) of ``R >= 2``
copies of a ``P``-node block whose signatures repeat exactly.  It is accepted
only if the copies also share the same *edge topology*:

* intra-copy edges, expressed as relative positions, are identical;
* copy ``c >= 1`` may additionally consume only copy ``c - 1`` (again at
  identical relative positions) or a fixed set of external producers that
  copy ``0`` also consumes (e.g. rotary tables computed once up-front);
* only the last copy may feed nodes after the run.

Among verified candidates of equal period and repeat, the alignment carrying
the fewest values from one copy to the next wins (the narrowest layer
interface, e.g. just the residual stream), then the earliest start.  This keeps
a node that merely *looks like* the block's last op (an in-place
position-embedding add before the first layer, structurally equal to the
residual add) out of the template's first copy.

These rules guarantee that :meth:`SimGraph.expand_layer_groups` of the folded
graph reproduces the original op-type multiset and weight bytes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from roofsim.ir.simgraph import LayerGroup, SimEdge, SimGraph, SimNode, TensorMeta

# Attributes that carry identity (names) rather than structure.
NON_STRUCTURAL_ATTRIBUTES = frozenset({"tied_weights", "source_module", "fx_node", "module_path"})


@dataclass(frozen=True)
class FoldCandidate:
    start: int
    period: int
    repeat: int

    @property
    def coverage(self) -> int:
        return self.period * self.repeat


def _tensor_sig(tensors: list[TensorMeta]) -> tuple[Any, ...]:
    return tuple(
        (tuple(str(d) for d in t.shape), t.dtype, t.quant_recipe, t.bytes_per_elem) for t in tensors
    )


def node_signature(node: SimNode) -> str:
    """Name-independent structural signature of a single node."""
    attrs = {k: v for k, v in node.attributes.items() if k not in NON_STRUCTURAL_ATTRIBUTES}
    payload = (
        node.op_type.value if hasattr(node.op_type, "value") else str(node.op_type),
        node.compute_dtype,
        json.dumps(attrs, sort_keys=True, default=str),
        _tensor_sig(node.inputs),
        _tensor_sig(node.weights),
        _tensor_sig(node.outputs),
    )
    return repr(payload)


class _FoldContext:
    def __init__(self, graph: SimGraph) -> None:
        self.order = [n for n in graph.topological_order() if n.layer_group_id is None]
        self.index = {n.node_id: i for i, n in enumerate(self.order)}
        self.sigs = [node_signature(n) for n in self.order]
        self.preds: list[set[int]] = [set() for _ in self.order]
        self.succs: list[set[int]] = [set() for _ in self.order]
        # Edges touching already-grouped nodes are treated as external (-1).
        for e in graph.edges:
            s = self.index.get(e.src, -1)
            d = self.index.get(e.dst, -1)
            if d >= 0:
                self.preds[d].add(s)
            if s >= 0:
                self.succs[s].add(d if d >= 0 else len(self.order) + 1)

    # ------------------------------------------------------------ candidates
    def candidates(self, lo: int, hi: int, min_period: int, min_repeat: int) -> list[FoldCandidate]:
        out: list[FoldCandidate] = []
        sigs = self.sigs
        for p in range(min_period, (hi - lo) // min_repeat + 1):
            k = lo
            while k + p < hi:
                if sigs[k] != sigs[k + p]:
                    k += 1
                    continue
                a = k
                while k + p < hi and sigs[k] == sigs[k + p]:
                    k += 1
                run = k - a
                repeat = 1 + run // p
                if repeat >= min_repeat:
                    slack = run - (repeat - 1) * p
                    for start in range(a, a + slack + 1):
                        out.append(FoldCandidate(start, p, repeat))
        out.sort(key=lambda c: (-c.coverage, c.period, c.start))
        return out

    # ---------------------------------------------------------- verification
    def verify(self, cand: FoldCandidate) -> bool:
        return self.carried(cand) is not None

    def carried(self, cand: FoldCandidate) -> int | None:
        """Number of values copy ``c`` reads from copy ``c - 1``, or ``None`` if ``cand`` is invalid."""
        s, p, r = cand.start, cand.period, cand.repeat
        end = s + p * r
        ext_ref: set[int] | None = None
        ext0: set[int] = set()
        pattern_ref: list[tuple[frozenset[int], frozenset[int]]] | None = None
        internal_ref: list[frozenset[int]] = []
        for c in range(r):
            base = s + c * p
            ext_c: set[int] = set()
            pattern: list[tuple[frozenset[int], frozenset[int]]] = []
            for j in range(p):
                k = base + j
                internal: set[int] = set()
                prev: set[int] = set()
                for q in self.preds[k]:
                    if base <= q < base + p:
                        internal.add(q - base)
                    elif c > 0 and base - p <= q < base:
                        prev.add(q - (base - p))
                    elif q < s or q < 0:
                        (ext0 if c == 0 else ext_c).add(q)
                    else:
                        return None  # consumes an older copy or a later node
                for q in self.succs[k]:
                    if base <= q < base + p:
                        continue
                    if c < r - 1 and base + p <= q < base + 2 * p:
                        continue
                    if c == r - 1 and q >= end:
                        continue
                    return None
                pattern.append((frozenset(internal), frozenset(prev)))
            if c == 0:
                internal_ref = [x[0] for x in pattern]
                continue
            if [x[0] for x in pattern] != internal_ref:
                return None
            if pattern_ref is None:
                pattern_ref, ext_ref = pattern, ext_c
            elif pattern != pattern_ref or ext_c != ext_ref:
                return None
        if ext_ref is not None and not ext_ref <= ext0:
            return None
        return len(set().union(*(prev for _, prev in pattern_ref))) if pattern_ref else 0

    def _first_valid(self, cand: FoldCandidate, min_repeat: int) -> tuple[FoldCandidate, int] | None:
        for repeat in range(cand.repeat, min_repeat - 1, -1):
            trial = FoldCandidate(cand.start, cand.period, repeat)
            carried = self.carried(trial)
            if carried is not None:
                return trial, carried
        return None

    def find(self, lo: int, hi: int, min_period: int, min_repeat: int) -> FoldCandidate | None:
        cands = self.candidates(lo, hi, min_period, min_repeat)
        for i, cand in enumerate(cands):
            hit = self._first_valid(cand, min_repeat)
            if hit is None:
                continue
            best, best_carried = hit
            # Other alignments of the same block size: keep the narrowest interface.
            for other in cands[i + 1:]:
                if (other.coverage, other.period) != (cand.coverage, cand.period):
                    break
                alt = self._first_valid(other, min_repeat)
                if alt is not None and alt[0].repeat == best.repeat and alt[1] < best_carried:
                    best, best_carried = alt
            return best
        return None


def find_repeated_blocks(
    graph: SimGraph, *, min_block_size: int = 4, min_repeat: int = 2
) -> list[FoldCandidate]:
    """Return non-overlapping fold candidates (indices into the topological order)."""
    if min_block_size < 1 or min_repeat < 2:
        raise ValueError("min_block_size must be >= 1 and min_repeat >= 2")
    ctx = _FoldContext(graph)
    found: list[FoldCandidate] = []
    pending = [(0, len(ctx.order))]
    while pending:
        lo, hi = pending.pop()
        if hi - lo < min_block_size * min_repeat:
            continue
        cand = ctx.find(lo, hi, min_block_size, min_repeat)
        if cand is None:
            continue
        found.append(cand)
        pending.append((lo, cand.start))
        pending.append((cand.start + cand.coverage, hi))
    found.sort(key=lambda c: c.start)
    return found


def fold_repeated_blocks(
    graph: SimGraph,
    *,
    min_block_size: int = 4,
    min_repeat: int = 2,
    stage: str = "custom",
    group_prefix: str = "repeated_block",
) -> SimGraph:
    """Return a new graph with structurally repeated blocks folded into ``LayerGroup``s.

    Nodes already assigned to a layer group are left untouched.  The first copy of
    every repeated block becomes the template (keeping its node ids); later copies
    are removed and their external edges are re-attached to the template.
    """
    ctx = _FoldContext(graph)
    folds = find_repeated_blocks(graph, min_block_size=min_block_size, min_repeat=min_repeat)
    result = SimGraph.from_dict(graph.to_dict())
    if not folds:
        return result

    existing = {g.group_id for g in result.layer_groups}
    remap: dict[str, str] = {}  # removed node id -> template node id
    owner: dict[str, tuple[str, int]] = {}  # node id -> (group id, copy index)
    new_groups: list[LayerGroup] = []
    counter = 0
    for cand in folds:
        while f"{group_prefix}_{counter}" in existing:
            counter += 1
        gid = f"{group_prefix}_{counter}"
        existing.add(gid)
        counter += 1
        new_groups.append(
            LayerGroup(
                group_id=gid,
                repeat=cand.repeat,
                stage=stage,
                display_name=f"Repeated block ({cand.period} ops x {cand.repeat})",
            )
        )
        for c in range(cand.repeat):
            for j in range(cand.period):
                nid = ctx.order[cand.start + c * cand.period + j].node_id
                owner[nid] = (gid, c)
                if c > 0:
                    remap[nid] = ctx.order[cand.start + j].node_id

    result.layer_groups.extend(new_groups)
    kept: list[SimNode] = []
    for node in result.nodes:
        if node.node_id in remap:
            continue
        if node.node_id in owner:
            node.layer_group_id = owner[node.node_id][0]
        kept.append(node)
    result.nodes = kept

    edges: list[SimEdge] = []
    seen: set[tuple[str, str, str, str | None]] = set()
    for e in graph.edges:
        so, do = owner.get(e.src), owner.get(e.dst)
        if so is not None and do is not None and so[0] == do[0]:
            if not (so[1] == 0 and do[1] == 0):
                continue  # replicated / inter-copy recurrence is implicit
        src = remap.get(e.src, e.src)
        dst = remap.get(e.dst, e.dst)
        key = (src, dst, e.edge_kind, e.tensor_name)
        if key in seen:
            continue
        seen.add(key)
        edges.append(SimEdge(src=src, dst=dst, edge_kind=e.edge_kind, tensor_name=e.tensor_name))
    result.edges = edges
    errors = result.validate()
    if errors:  # pragma: no cover - defensive; verification should prevent this
        raise ValueError("Folded SimGraph is invalid: " + "; ".join(errors))
    return result
