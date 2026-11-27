"""Torch-free structural assertions shared by the SGLang / vLLM model suites (Issue #34).

Every check takes plain captured documents (``SimGraph`` dicts + capture
report dicts, as written by ``run_capture.py``) and returns a list of
human-readable failures, so it can be unit-tested in CI without torch and
re-used by both framework harnesses.
"""

from __future__ import annotations

import json
import tempfile
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from roofsim.cost.roofline import kv_cache_inputs
from roofsim.ir.simgraph import OpType, SimGraph


def weight_bytes(graph: SimGraph) -> float:
    """Resident weight bytes of ``graph`` (layer groups expanded by ``repeat``)."""
    return float(sum(w.nbytes() * graph.effective_repeat(n) for n in graph.nodes for w in n.weights))


def op_multiset(graph: SimGraph) -> Counter[str]:
    """Op-type histogram of ``graph`` with layer groups expanded by ``repeat``."""
    out: Counter[str] = Counter()
    for n in graph.nodes:
        out[n.op_type.value] += graph.effective_repeat(n)
    return out


def check_validate_roundtrip(graph: SimGraph) -> list[str]:
    errors = [f"validate: {e}" for e in graph.validate()]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{graph.graph_id}.simgraph.json"
        graph.save(path)
        reloaded = SimGraph.load(path)
    if reloaded.to_dict() != graph.to_dict():
        errors.append(".simgraph.json round-trip changed the graph")
    return errors


def check_unmapped(report: Mapping[str, Any], allow_list: Mapping[str, str]) -> list[str]:
    return [
        f"unmapped op {op!r} (x{n}) is not in the manifest allow-list"
        for op, n in sorted(report.get("unmapped_ops", {}).items())
        if op not in allow_list
    ]


def check_weights(
    graph: SimGraph, unfolded: SimGraph | None, report: Mapping[str, Any], param_bytes: float
) -> list[str]:
    """Folded == unfolded weight bytes, and weights account for every parameter byte.

    ``weights = parameters - unread + derived`` where *unread* parameters are
    replaced at load time by *derived* re-laid-out copies (``CaptureReport``).
    """
    errors: list[str] = []
    folded = weight_bytes(graph)
    if unfolded is not None:
        flat = weight_bytes(unfolded)
        if folded != flat:
            errors.append(f"folded weight bytes {folded} != unfolded {flat}")
    unread = sum(report.get("unread_weights", {}).values())
    derived = sum(report.get("derived_weights", {}).values())
    expected = param_bytes - unread + derived
    if folded != expected:
        errors.append(
            f"weight bytes {folded} != parameter bytes {param_bytes} - unread {unread} + derived {derived}"
        )
    return errors


def check_folding(
    graph: SimGraph, unfolded: SimGraph | None, num_layers: int, layer_period: int = 1, repeated_layers: int | None = None
) -> list[str]:
    """The decoder stack folds into one group with ``repeat == repeated layers / period``."""
    errors: list[str] = []
    expected_repeat = (repeated_layers if repeated_layers is not None else num_layers) // layer_period
    groups = graph.layer_groups
    if not groups:
        return [f"no layer group found (expected repeat == {expected_repeat})"]
    best = max(groups, key=lambda g: (g.repeat * sum(1 for n in graph.nodes if n.layer_group_id == g.group_id)))
    if best.repeat != expected_repeat:
        errors.append(f"largest layer group repeat {best.repeat} != expected {expected_repeat}")
    attn_in_group = [n for n in graph.nodes if n.layer_group_id == best.group_id and n.op_type is OpType.ATTENTION]
    if len(attn_in_group) != layer_period:
        errors.append(f"folded block holds {len(attn_in_group)} attention ops, expected {layer_period}")
    if unfolded is not None:
        if op_multiset(graph) != op_multiset(unfolded):
            errors.append("folded op multiset (x repeat) != unfolded op multiset")
        expanded = graph.expand_layer_groups()
        if Counter(n.op_type.value for n in expanded.nodes) != op_multiset(unfolded):
            errors.append("expand_layer_groups() does not reproduce the unfolded op multiset")
    return errors


def _attention_nodes(graph: SimGraph, decoder_only: bool) -> list[Any]:
    nodes = [n for n in graph.nodes if n.op_type is OpType.ATTENTION]
    if decoder_only:
        nodes = [n for n in nodes if kv_cache_inputs(n)]
    return nodes


def check_primitives(graph: SimGraph, expected: Mapping[str, Any], phase: str) -> list[str]:
    """Expected op types, attention geometry, KV cache declaration and MoE layout."""
    errors: list[str] = []
    present = {n.op_type.value for n in graph.nodes}
    missing = set(expected.get("op_types", [])) - present
    if missing:
        errors.append(f"missing op types {sorted(missing)}")
    attn = _attention_nodes(graph, decoder_only=True)
    if not attn:
        errors.append("no decoder attention node declares a KV cache")
    kind = expected.get("attention_kind")
    if isinstance(kind, Mapping):
        kind = kind.get(phase)
    for key, want in (("attention_kind", kind), ("num_q_heads", expected.get("num_q_heads")),
                      ("num_kv_heads", expected.get("num_kv_heads"))):
        if want is None:
            continue
        got = sorted({n.attributes.get(key) for n in attn}, key=str)
        if got != [want]:
            errors.append(f"decoder attention {key} {got} != {want!r}")
    for n in attn:
        caches = kv_cache_inputs(n)
        if not all(c.shape[:2] == ["B", "S_ctx"] for c in caches):
            errors.append(f"{n.node_id}: KV cache shapes {[c.shape for c in caches]} are not [B, S_ctx, ...]")
            break
    lm_heads = [n for n in graph.nodes if n.op_type is OpType.LM_HEAD]
    if len(lm_heads) != 1:
        errors.append(f"expected exactly one lm_head, found {len(lm_heads)}")
    elif expected.get("tied_embeddings") and not lm_heads[0].attributes.get("tied_weights"):
        errors.append("tied embeddings: lm_head should read the embedding table as a tied input")
    if expected.get("moe"):
        routers = [n for n in graph.nodes if n.op_type is OpType.MOE_ROUTER]
        experts = [n for n in graph.nodes if n.op_type in (OpType.MOE_FUSED, OpType.GROUPED_GEMM)]
        if not routers or not experts:
            errors.append("MoE model without moe_router + grouped/fused experts")
        for key, nodes in (("top_k", routers + experts), ("n_experts", experts)):
            got = {n.attributes.get(key) for n in nodes}
            if got != {expected[key]}:
                errors.append(f"MoE {key} {sorted(got, key=str)} != {expected[key]}")
        edges = {(e.src, e.dst) for e in graph.edges}
        if not any((r.node_id, x.node_id) in edges for r in routers for x in experts):
            errors.append("no router -> experts data edge")
    elif any(n.op_type in (OpType.MOE_ROUTER, OpType.MOE_FUSED) for n in graph.nodes):
        errors.append("dense model captured MoE ops")
    return errors


def check_vision_prefix(graph: SimGraph, expected: Mapping[str, Any], phase: str) -> list[str]:
    """VLM prefill holds a vision stack before the decoder; decode holds none."""
    if not expected.get("vision_prefix"):
        return []
    vision_attn = [n for n in graph.nodes if n.op_type is OpType.ATTENTION and not kv_cache_inputs(n)]
    n_vision = sum(graph.effective_repeat(n) for n in vision_attn)
    want = int(expected.get("vision_layers", 0)) if phase == "prefill" else 0
    if n_vision != want:
        return [f"{phase}: {n_vision} vision attention layers, expected {want}"]
    return []


def structural_signature(graph: SimGraph) -> list[Any]:
    """Name- and size-independent fingerprint: per node (in topological order)
    the op type, rank of every tensor, folding membership; plus edge topology."""
    order = graph.topological_order()
    index = {n.node_id: i for i, n in enumerate(order)}
    groups = {g.group_id: i for i, g in enumerate(graph.layer_groups)}
    nodes = [
        (
            n.op_type.value,
            groups.get(n.layer_group_id, -1),
            tuple(len(t.shape) for t in n.inputs),
            tuple(len(t.shape) for t in n.weights),
            tuple(len(t.shape) for t in n.outputs),
            n.attributes.get("attention_kind"),
        )
        for n in order
    ]
    edges = sorted({(index[e.src], index[e.dst]) for e in graph.edges})
    return [nodes, edges]


def check_scaling(reduced: SimGraph, full: SimGraph, reduced_layers: int, full_layers: int) -> list[str]:
    """The reduced capture is a faithful stand-in: same structure up to sizes / ``repeat``."""
    errors: list[str] = []
    if structural_signature(reduced) != structural_signature(full):
        errors.append("reduced and full-size captures differ structurally")
    if sorted(reduced.symbolic_dims) != sorted(full.symbolic_dims):
        errors.append(f"symbolic dims differ: {sorted(reduced.symbolic_dims)} vs {sorted(full.symbolic_dims)}")
    rr = sorted(g.repeat for g in reduced.layer_groups)
    fr = sorted(g.repeat for g in full.layer_groups)
    if len(rr) != len(fr):
        errors.append(f"layer group counts differ: {rr} vs {fr}")
    elif rr and (rr[-1] != reduced_layers or fr[-1] != full_layers):
        errors.append(f"decoder repeat {rr[-1]}/{fr[-1]} != layers {reduced_layers}/{full_layers}")
    return errors


def coverage_row(family: Mapping[str, Any], result: Mapping[str, Any]) -> dict[str, Any]:
    """One row of the docs coverage table (for both phases)."""
    row: dict[str, Any] = {"family": family["id"], "model_class": family["model_class"], "structure": family["structure"]}
    if "error" in result:
        row.update(captured=False, error=result["error"])
        return row
    row["captured"] = True
    for phase, entry in result["phases"].items():
        rep = entry["report"]
        graph = SimGraph.from_dict(entry["graph"])
        row[phase] = {
            "fx_nodes": rep["num_fx_nodes"],
            "sim_nodes": rep["num_sim_nodes"],
            "op_counts": dict(op_multiset(graph)),
            "unmapped": dict(rep.get("unmapped_ops", {})),
            "groups": [(g.group_id, g.repeat) for g in graph.layer_groups],
        }
    return row


def dumps(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True)


__all__ = [
    "check_folding",
    "check_primitives",
    "check_scaling",
    "check_unmapped",
    "check_validate_roundtrip",
    "check_vision_prefix",
    "check_weights",
    "coverage_row",
    "op_multiset",
    "structural_signature",
    "weight_bytes",
]
