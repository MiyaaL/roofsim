"""Lower + simulate assertions for captured production models (torch-free, Issue #34).

Drives a captured SimGraph through every fusion preset x deployment strategy
x chip x phase of the manifest's ``simulation`` section, reusing the
deployment / topology builders of the #33 invariant matrix
(``tests/fixtures/invariant_matrix.py``).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from typing import Any

from fixtures import invariant_matrix as im
from roofsim.cost.roofline import CostModelConfig
from roofsim.engine.dag_scheduler import simulate_step
from roofsim.ir.simgraph import OpType, SimGraph
from roofsim.passes.pipeline import lower_graph


def _bindings(graph: SimGraph, point: Mapping[str, int]) -> dict[str, int]:
    b = dict(point)
    unbound = sorted(set(graph.symbolic_dims) - set(b))
    if unbound:
        raise ValueError(f"captured graph has unbound symbols {unbound}")
    return b


def simulate_matrix(graph: SimGraph, phase: str, sim: Mapping[str, Any]) -> tuple[dict[tuple[str, ...], Any], list[str]]:
    """Run ``simulate_step`` over presets x strategies x chips; returns results and failures."""
    results: dict[tuple[str, ...], Any] = {}
    errors: list[str] = []
    point = sim["points"][phase]
    b = _bindings(graph, point)
    for preset, strategy, chip in itertools.product(sim["presets"], sim["strategies"], sim["chips"]):
        key = (preset, strategy, chip)
        try:
            dep = im.strategy_deployment(strategy, preset)
            role = im.role_for(strategy, phase)
            lowered = lower_graph(graph, dep, role, bindings=b, topology=im.chip_topology(chip))
            low_errors = lowered.validate()
            if low_errors:
                errors.append(f"{key}: lowered graph invalid: {low_errors[:2]}")
                continue
            result = simulate_step(graph, im.chip_topology(chip), dep, role, phase, b,
                                   CostModelConfig.from_deployment(dep))
        except Exception as exc:  # noqa: BLE001 - every failing cell is reported
            errors.append(f"{key}: {type(exc).__name__}: {exc}")
            continue
        if not (math.isfinite(result.total_step_ms) and result.total_step_ms > 0):
            errors.append(f"{key}: non-positive step time {result.total_step_ms}")
        results[key] = (lowered, result)
    return results, errors


def tp_all_reduce_count(lowered: SimGraph) -> int:
    """TP ``all_reduce`` executions per step: nodes + fused members, times their layer-group repeat."""
    repeat = {g.group_id: g.repeat for g in lowered.layer_groups}
    count = 0
    for n in lowered.nodes:
        attrs = [n.attributes] if n.op_type is OpType.COLLECTIVE else [
            m.get("attributes") or {} for m in (n.attributes.get("members") or []) if m.get("op_type") == "collective"]
        hits = sum(1 for a in attrs if (a.get("collective_kind"), a.get("parallelism")) == ("all_reduce", "tp"))
        count += hits * repeat.get(n.layer_group_id, 1)
    return count


def expected_tp_all_reduces(expected: Mapping[str, Any], phase: str) -> int:
    """Exactly two per transformer layer (attention + MLP/MoE block; Issue #43).

    The vision tower runs in prefill only (``vision_prefix``).
    """
    layers = expected["num_layers"]
    if phase == "prefill" and expected.get("vision_prefix"):
        layers += expected.get("vision_layers", 0)
    return 2 * layers


def check_simulation_semantics(
    results: Mapping[tuple[str, ...], Any], phase: str, expected: Mapping[str, Any], sim: Mapping[str, Any]
) -> list[str]:
    """Deployment-level invariants on the simulated matrix."""
    errors: list[str] = []
    for (preset, strategy, chip), (lowered, result) in results.items():
        where = f"({preset}, {strategy}, {chip}, {phase})"
        kinds = {(n.attributes.get("collective_kind"), n.attributes.get("parallelism"))
                 for n in lowered.nodes if n.op_type is OpType.COLLECTIVE}
        members = [m for n in lowered.nodes for m in (n.attributes.get("members") or [])]
        kinds |= {((m.get("attributes") or {}).get("collective_kind"), (m.get("attributes") or {}).get("parallelism"))
                  for m in members if m.get("op_type") == "collective"}
        if strategy == "TP" and ("all_reduce", "tp") not in kinds:
            errors.append(f"{where}: TP deployment inserted no TP all_reduce")
        if strategy == "TP" and "num_layers" in expected:
            got, want = tp_all_reduce_count(lowered), expected_tp_all_reduces(expected, phase)
            if got != want:
                errors.append(f"{where}: {got} TP all_reduces per step, expected {want} (2 per layer)")
        if strategy == "EP" and expected.get("moe") and ("all_to_all", "ep") not in kinds:
            errors.append(f"{where}: EP deployment inserted no all_to_all dispatch/combine")
        if strategy == "P-D" and phase == "prefill":
            kv = [o for o in result.op_results if o.op_type == "kv_transfer"]
            if not kv or not all(o.comm_bytes > 0 for o in kv):
                errors.append(f"{where}: P-D prefill has no positive kv_transfer payload")
        if result.hbm_breakdown_gb.get("kv_cache", 0.0) <= 0:
            errors.append(f"{where}: no KV-cache footprint")
    return errors


def check_context_sensitivity(graph: SimGraph, phase: str, sim: Mapping[str, Any]) -> list[str]:
    """Decode step time / KV footprint must grow with the cached context."""
    if phase != "decode":
        return []
    dep = im.strategy_deployment("colocated_tp1", "none")
    chip = sim["chips"][0]
    out = []
    for ctx in (1024, 8192):
        b = dict(sim["points"][phase], S_ctx=ctx)
        out.append(simulate_step(graph, im.chip_topology(chip), dep, "worker", phase, b,
                                 CostModelConfig.from_deployment(dep)))
    errors = []
    if not out[1].hbm_breakdown_gb["kv_cache"] > out[0].hbm_breakdown_gb["kv_cache"]:
        errors.append("decode KV-cache footprint does not grow with S_ctx")
    if not out[1].total_step_ms > out[0].total_step_ms:
        errors.append("decode step time does not grow with S_ctx")
    return errors


__all__ = ["check_context_sensitivity", "check_simulation_semantics", "simulate_matrix"]
