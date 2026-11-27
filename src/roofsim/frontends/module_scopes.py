"""Module-scope collapsing plan for FX capture (pure standard library).

Production runtimes (SGLang, vLLM) express their kernels as ``nn.Module``
layers -- ``RMSNorm``, ``TopK``, ``FusedMoE``, ``LogitsProcessor``, rotary
embeddings ...  Their CPU / reference ``forward`` decomposes into many small
ATen ops, so op-by-op mapping loses the layer identity (an RMSNorm becomes six
``elementwise`` nodes, a fused MoE an ``index`` + ``einsum`` chain).

``torch.export`` and TorchDynamo record for every FX node the stack of module
*calls* it ran under (``node.meta["nn_module_stack"]``, outermost first).  A
registry rule whose pattern names a module class -- ``module::<module>.<Class>``,
the convention :func:`~roofsim.frontends.fx_capture.candidate_names` already
uses for ``call_module`` nodes -- marks every call of that class as **one**
canonical op: all FX nodes executed inside the call are collapsed into a single
SimNode.

Semantics
---------
* The **outermost** matching frame wins (a matched module swallows matched
  sub-modules).
* A *scope* is one module call: the stack key (``...layers.0.norm``, or
  ``...rotary_emb@2`` for the third call of a shared module instance).
* Collapsing must keep the graph a DAG.  :func:`plan_collapse` contracts every
  scope into one vertex, topologically sorts the contracted graph and rejects
  (with a warning) every scope that lies on a cycle, repeating until acyclic.
  Rejected scopes fall back to op-level mapping.
* :func:`peel_prologue` optionally splits a scope at its *join point* -- the
  first member depending on every external activation input -- so a fused
  ``residual add + RMSNorm`` layer becomes an ``elementwise`` add followed by a
  ``norm`` (keeping the residual add visible to the sharding pass).

Everything here works on plain names, so it is unit-testable without PyTorch.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class StackFrame:
    """One entry of ``nn_module_stack``: a single module call."""

    key: str
    path: str
    qualname: str


@dataclass
class ScopeEntry:
    """One FX node in graph order, reduced to what scope planning needs."""

    name: str
    stack: tuple[StackFrame, ...] = ()
    uses: tuple[str, ...] = ()
    eligible: bool = True


@dataclass
class ModuleScope:
    """A module call collapsed into one canonical op."""

    key: str
    path: str
    qualname: str
    candidates: list[str]
    rule: Any
    members: list[str] = field(default_factory=list)


@dataclass
class CollapsePlan:
    """Result of :func:`plan_collapse`.

    ``order`` lists, in a valid topological order, either FX node names
    (op-level conversion) or ``("scope", key)`` tuples (collapsed scopes).
    """

    order: list[str | tuple[str, str]]
    scopes: dict[str, ModuleScope]
    warnings: list[str]


def module_candidates(qualname: str) -> list[str]:
    """Registry candidate names for a module class (most specific first)."""
    short = qualname.rsplit(".", 1)[-1]
    out = [f"module::{qualname}"]
    if short != qualname:
        out.append(f"module::{short}")
    return out


def parse_module_stack(stack: Mapping[str, Any] | None) -> tuple[StackFrame, ...]:
    """Convert an FX ``nn_module_stack`` mapping into frames (outermost first).

    Values are ``(path, qualified_class)`` pairs; the class may be a string
    (torch.export) or a type (TorchDynamo).  Malformed entries are ignored.
    """
    frames: list[StackFrame] = []
    for key, value in (stack or {}).items():
        if not isinstance(value, (tuple, list)) or len(value) < 2:
            continue
        path, cls = value[0], value[1]
        if isinstance(cls, type):
            cls = f"{cls.__module__}.{cls.__qualname__}"
        if not isinstance(path, str) or not isinstance(cls, str):
            continue
        frames.append(StackFrame(key=str(key), path=path, qualname=cls))
    return tuple(frames)


def assign_scopes(
    entries: Sequence[ScopeEntry], resolve: Callable[[list[str]], Any | None]
) -> dict[str, ModuleScope]:
    """Assign every eligible entry to the outermost frame whose class ``resolve`` maps."""
    rule_cache: dict[str, Any | None] = {}
    scopes: dict[str, ModuleScope] = {}
    for entry in entries:
        if not entry.eligible:
            continue
        for frame in entry.stack:
            if frame.qualname not in rule_cache:
                rule_cache[frame.qualname] = resolve(module_candidates(frame.qualname))
            rule = rule_cache[frame.qualname]
            if rule is None:
                continue
            scope = scopes.get(frame.key)
            if scope is None:
                scope = scopes[frame.key] = ModuleScope(
                    key=frame.key,
                    path=frame.path,
                    qualname=frame.qualname,
                    candidates=module_candidates(frame.qualname),
                    rule=rule,
                )
            scope.members.append(entry.name)
            break
    return scopes


def _strongly_connected(vertices: Iterable[str], succ: Mapping[str, set[str]]) -> list[list[str]]:
    """Iterative Tarjan SCC over ``vertices`` (edges restricted to ``vertices``)."""
    allowed = set(vertices)
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    out: list[list[str]] = []
    counter = 0
    for root in sorted(allowed):
        if root in index:
            continue
        work: list[tuple[str, Iterable[str]]] = [(root, iter(sorted(succ.get(root, ()) & allowed)))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            v, it = work[-1]
            advanced = False
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    work.append((w, iter(sorted(succ.get(w, ()) & allowed))))
                    advanced = True
                    break
                if w in on_stack:
                    low[v] = min(low[v], index[w])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[v])
            if low[v] == index[v]:
                comp: list[str] = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    comp.append(w)
                    if w == v:
                        break
                out.append(comp)
    return out


def _contracted_order(
    entries: Sequence[ScopeEntry], owner: Mapping[str, str]
) -> tuple[list[str], set[str], dict[str, set[str]]]:
    """Kahn order of the graph with every scope contracted to ``"\\x00" + key``."""
    position = {e.name: i for i, e in enumerate(entries)}

    def vertex(name: str) -> str:
        key = owner.get(name)
        return "\x00" + key if key is not None else name

    first: dict[str, int] = {}
    succ: dict[str, set[str]] = {}
    indeg: dict[str, int] = {}
    for e in entries:
        v = vertex(e.name)
        first.setdefault(v, position[e.name])
        succ.setdefault(v, set())
        indeg.setdefault(v, 0)
    for e in entries:
        dst = vertex(e.name)
        for u in e.uses:
            if u not in position:
                continue
            src = vertex(u)
            if src != dst and dst not in succ[src]:
                succ[src].add(dst)
                indeg[dst] += 1
    heap = [(first[v], v) for v, d in indeg.items() if d == 0]
    heapq.heapify(heap)
    order: list[str] = []
    while heap:
        _, v = heapq.heappop(heap)
        order.append(v)
        for w in succ[v]:
            indeg[w] -= 1
            if indeg[w] == 0:
                heapq.heappush(heap, (first[w], w))
    remaining = {v for v, d in indeg.items() if d > 0}
    return order, remaining, succ


def plan_collapse(
    entries: Sequence[ScopeEntry], resolve: Callable[[list[str]], Any | None]
) -> CollapsePlan:
    """Plan which module scopes to collapse and a topological conversion order."""
    scopes = assign_scopes(entries, resolve)
    warnings: list[str] = []
    while True:
        owner = {m: key for key, s in scopes.items() for m in s.members}
        order, remaining, succ = _contracted_order(entries, owner)
        if not remaining:
            break
        rejected: set[str] = set()
        for comp in _strongly_connected(remaining, succ):
            keys = [v[1:] for v in comp if v.startswith("\x00")]
            if len(comp) > 1:
                rejected.update(keys)
        if not rejected:  # pragma: no cover - the uncontracted graph is a DAG
            raise ValueError("FX graph is cyclic")
        for key in sorted(rejected):
            s = scopes.pop(key)
            warnings.append(
                f"module scope {s.path!r} ({s.qualname}) not collapsed: collapsing it would create a cycle"
            )
    out: list[str | tuple[str, str]] = [("scope", v[1:]) if v.startswith("\x00") else v for v in order]
    return CollapsePlan(order=out, scopes=scopes, warnings=warnings)


def _ancestors_within(start: Iterable[str], uses: Mapping[str, Iterable[str]], members: set[str]) -> set[str]:
    seen: set[str] = set()
    stack = [s for s in start if s in members]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        stack.extend(u for u in uses.get(name, ()) if u in members and u not in seen)
    return seen


def peel_prologue(
    members: Sequence[str],
    uses: Mapping[str, Iterable[str]],
    activation_inputs: Mapping[str, Iterable[str]],
    casts: Mapping[str, str] | None = None,
) -> tuple[list[str], list[str]]:
    """Split ``members`` (graph order) into ``(prologue, rest)`` at the join point.

    ``activation_inputs[m]`` lists the external activation tensors member ``m``
    reads directly.  The join point is the first member whose in-scope ancestor
    cone reads every external activation input of the scope; the prologue is
    that cone, plus every member listed in ``casts`` (member -> the member it is
    a pure dtype conversion of) whose source is already in the prologue.
    Returns ``([], members)`` when the scope has fewer than two activation
    inputs, no join point exists, or the prologue would be the whole scope.
    """
    member_set = set(members)
    needed: set[str] = set()
    for m in members:
        needed.update(activation_inputs.get(m, ()))
    if len(needed) < 2:
        return [], list(members)
    reads: dict[str, set[str]] = {}
    for m in members:
        acc = set(activation_inputs.get(m, ()))
        for u in uses.get(m, ()):
            if u in reads:
                acc |= reads[u]
        reads[m] = acc
        if acc >= needed:
            cone = _ancestors_within([m], uses, member_set)
            for x in members:
                if (casts or {}).get(x) in cone:
                    cone.add(x)
            if cone == member_set:
                return [], list(members)
            return [x for x in members if x in cone], [x for x in members if x not in cone]
    return [], list(members)


def look_through(name: str, casts: Mapping[str, str]) -> str:
    """Follow ``casts`` (member -> source member) to the original producer."""
    seen = {name}
    while name in casts and casts[name] not in seen:
        name = casts[name]
        seen.add(name)
    return name


__all__ = [
    "CollapsePlan",
    "ModuleScope",
    "ScopeEntry",
    "StackFrame",
    "assign_scopes",
    "look_through",
    "module_candidates",
    "parse_module_stack",
    "peel_prologue",
    "plan_collapse",
]
