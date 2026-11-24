#!/usr/bin/env python3
"""Bootstrap initial Milestone M1 & M2 GitHub Issues for Agent A (Orchestrator)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gh_ops  # noqa: E402

INITIAL_TASKS = [
    {
        "title": "[M1-01] Complete Canonical SimGraph IR, Symbolic Specialization & Layer-Group Folding",
        "type": "feature",
        "area": "ir",
        "priority": "p0",
        "ready": True,
        "body": (
            "## Milestone Reference\nM1-01\n\n"
            "## Objective\nComplete `roofsim.ir.simgraph` with symbolic dimension binding (`B`, `S_new`, `S_ctx`, `E_active`), "
            "layer-group folding/unfolding helpers, and strict JSON Schema conformance.\n\n"
            "## Acceptance Criteria (Agent D)\n- Pure stdlib (no torch dependency).\n"
            "- Unit tests cover DAG validation, round-trip `.simgraph.json`, and symbolic shape evaluation."
        ),
    },
    {
        "title": "[M1-02] Implement Topology-Aware Hierarchical Cluster Hardware & Routing Model",
        "type": "feature",
        "area": "topology",
        "priority": "p0",
        "ready": True,
        "body": (
            "## Milestone Reference\nM1-02\n\n"
            "## Objective\nImplement `ClusterTopology` rank placement, heterogeneous P/D role lookup, chip precision fallback "
            "(e.g. FP4 native on B300 vs dequant_to_fp8 on H200), and automatic intra-node NVLink vs inter-node IB/RoCE routing.\n\n"
            "## Acceptance Criteria (Agent D)\n- Verified across single-node homogeneous, multi-node cross-RoCE, and heterogeneous P/D topologies."
        ),
    },
    {
        "title": "[M1-03] Implement Pluggable Fusion Presets, graph_patch.json & Parallelism Sharding Passes",
        "type": "feature",
        "area": "passes",
        "priority": "p0",
        "ready": False,
        "body": (
            "## Milestone Reference\nM1-03\n\n"
            "## Objective\nImplement `PassPipeline`, generic elementwise/QKV fusion, configurable engine presets "
            "(`sglang_megamoe`, `deepep_unfused`, `vllm_default`), custom JSON fusion groups, and TP/DP/EP/PP/CP sharding + collective injection."
        ),
    },
    {
        "title": "[M1-04] Implement Dual-Mode Physical Roofline Cost Model & Multi-Stream DAG Scheduler",
        "type": "feature",
        "area": "cost-model",
        "priority": "p0",
        "ready": False,
        "body": (
            "## Milestone Reference\nM1-04\n\n"
            "## Objective\nImplement 4-way bounds (`T_compute`, `T_hbm`, `T_comm` with alpha+beta Ring/Tree/AllToAll, optional `T_launch`), "
            "optional SM contention & calibrated eta(M,N,K), HBM capacity check, and L1 multi-resource DAG critical-path solver."
        ),
    },
    {
        "title": "[M1-05] Build CLI Simulate/Sweep Engine & Exporters (Perfetto, Excel, HTML, CSV)",
        "type": "feature",
        "area": "exporters",
        "priority": "p1",
        "ready": False,
        "body": (
            "## Milestone Reference\nM1-05\n\n"
            "## Objective\nWire end-to-end `roofsim simulate` / `roofsim sweep` CLI commands and exporters for terminal tables, "
            "Perfetto JSON timelines, Excel (.xlsx), and standalone HTML reports."
        ),
    },
    {
        "title": "[M2-01] Build Canonical Op Registry & Dual FX Capture (Offline FakeTensor + Online vLLM/SGLang Hook)",
        "type": "feature",
        "area": "fx-frontend",
        "priority": "p1",
        "ready": False,
        "body": (
            "## Milestone Reference\nM2-01 / M2-02 / M2-03\n\n"
            "## Objective\nImplement pluggable `aten`/`vllm`/`sglang` op mapping rules, zero-GPU FakeTensor `torch.fx`/`torch.export` capture, "
            "and lightweight online `torch.compile` backend hook dumping portable `.simgraph.json`."
        ),
    },
    {
        "title": "[M2-04] Agent B: Establish Lightweight Structural Coverage Model Matrix (GQA / MoE / MLA / VLM)",
        "type": "test-gap",
        "area": "qa",
        "priority": "p1",
        "ready": True,
        "body": (
            "## Milestone Reference\nM2-04\n\n"
            "## Objective\nCreate compact structurally-complete reference models (Mini Dense GQA, Mini Sparse MoE, Mini MLA/Sparse, Mini VLM) "
            "and invariant test assertions across chips and parallelism strategies to verify framework-level generality without overfitting one model."
        ),
    },
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bootstrap Milestone M1/M2 GitHub Issues (Agent A)")
    parser.add_argument("--repo", help="GitHub repo slug <owner>/<repo>")
    parser.add_argument("--dry-run", action="store_true", help="Preview issues without calling GitHub API")
    args = parser.parse_args(argv)

    client = gh_ops.GitHubClient(repo=gh_ops.detect_repo_slug(args.repo), dry_run=args.dry_run)
    for task in INITIAL_TASKS:
        role_label = "role:qa" if task["type"] == "test-gap" else "role:manager"
        status_label = "status:ready-for-dev" if task["ready"] else "status:todo"
        labels = [
            f"type:{task['type']}",
            f"area:{task['area']}",
            f"priority:{task['priority']}",
            status_label,
            role_label,
        ]
        client.create_issue(task["title"], task["body"], labels)
    return 0


if __name__ == "__main__":
    sys.exit(main())
