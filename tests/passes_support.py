"""Shared helpers for the M1-03 pass test suites (not a test module itself)."""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
TESTS = ROOT / "tests"
for _p in (str(SRC), str(TESTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fixtures import models as fixture_models  # noqa: E402
from fixtures import parallelism_matrix  # noqa: E402
from roofsim.ir.simgraph import OpType, SimGraph  # noqa: E402

PRESETS = ("none", "vllm_default", "deepep_unfused", "sglang_megamoe")
MOE_FIXTURES = ("mini_sparse_moe", "mini_mla_sparse")
DENSE_FIXTURE = "mini_dense_gqa"
PD_DEPLOYMENT_PATH = ROOT / "configs" / "deployments" / "pd_dep4_megamoe.json"
SINGLE_NODE_CLUSTER_PATH = ROOT / "configs" / "hardware" / "cluster_b300_single_node.json"


def fixture_graphs() -> dict[str, SimGraph]:
    graphs = fixture_models.build_all_simgraphs()
    graphs["mini_pd"] = parallelism_matrix.build_pd_simgraph()
    return graphs


def deployments() -> dict[str, dict[str, Any]]:
    return parallelism_matrix.build_deployments()


def with_preset(deployment: dict[str, Any], preset: str) -> dict[str, Any]:
    dep = copy.deepcopy(deployment)
    dep.setdefault("fusions", {})["preset"] = preset
    return dep


def single_role_deployment(
    *, tp: int = 1, dp: int = 1, ep: int = 1, pp: int = 1, cp: int = 1, mode: str = "colocated"
) -> dict[str, Any]:
    n = math.lcm(tp * dp * cp, ep) * pp
    return {
        "schema_version": "0.1",
        "deployment_id": "unit",
        "runtime": "generic",
        "mode": mode,
        "roles": {
            "worker": {
                "node_bindings": [f"node-0:0-{n - 1}"],
                "tp": tp,
                "dp": dp,
                "ep": ep,
                "pp": pp,
                "cp": cp,
            }
        },
        "fusions": {"preset": "none", "custom_fusion_groups": []},
    }


def roundtrip(graph: SimGraph) -> SimGraph:
    return SimGraph.from_dict(json.loads(graph.to_json()))


def weight_bytes(graph: SimGraph) -> float:
    """Total resolvable weight bytes (tensors with unresolvable shapes are skipped)."""
    total = 0.0
    for tensor in all_weights(graph):
        try:
            total += tensor.nbytes(_dims(graph))
        except ValueError:
            continue
    return total


def all_weights(graph: SimGraph) -> list:
    return [t for node in graph.nodes for t in node.weights]


def weight_signature(graph: SimGraph) -> list[str]:
    """Order-insensitive multiset of weight tensors (exact, symbol-agnostic)."""
    return sorted(json.dumps(t.to_dict(), sort_keys=True) for t in all_weights(graph))


def _dims(graph: SimGraph) -> dict[str, int]:
    dims = {k: v for k, v in graph.symbolic_dims.items() if isinstance(v, int)}
    for sym in ("M", "B", "S_ctx", "S_prefill", "M_vis"):
        dims.setdefault(sym, 7)
    return dims


def collectives(graph: SimGraph, kind: str | None = None) -> list:
    return [
        n
        for n in graph.nodes
        if n.op_type is OpType.COLLECTIVE
        and (kind is None or n.attributes.get("collective_kind") == kind)
    ]


def inserted(graph: SimGraph) -> list:
    return [n for n in graph.nodes if n.execution.get("sharding", {}).get("inserted_by")]


def count_members_safe(graph: SimGraph) -> int:
    from roofsim.passes.fusion import count_members

    return count_members(graph)
