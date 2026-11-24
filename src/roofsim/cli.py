"""RoofSim CLI entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from roofsim import __version__
from roofsim.hardware.topology import ClusterTopology
from roofsim.ir.simgraph import SimGraph


def _detect_and_validate(path: Path) -> tuple[str, list[str]]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if "cluster_id" in data and "chip_profiles" in data:
        topo = ClusterTopology.from_dict(data)
        return "cluster_hardware", topo.validate()
    if "graph_id" in data and "nodes" in data and "edges" in data:
        graph = SimGraph.from_dict(data)
        return "simgraph", graph.validate()
    if "deployment_id" in data and "roles" in data:
        errs: list[str] = []
        if data.get("schema_version") != "0.1":
            errs.append(f"Unsupported schema_version: {data.get('schema_version')}")
        if not data.get("roles"):
            errs.append("deployment.roles must not be empty")
        return "deployment", errs
    if "workload_id" in data and "scenarios" in data:
        errs = []
        if data.get("schema_version") != "0.1":
            errs.append(f"Unsupported schema_version: {data.get('schema_version')}")
        if not data.get("scenarios"):
            errs.append("workload.scenarios must not be empty")
        return "workload", errs
    return "unknown", ["Unrecognized RoofSim JSON document structure"]


def _cmd_validate(args: argparse.Namespace) -> int:
    had_error = False
    for raw_path in args.files:
        p = Path(raw_path)
        if not p.exists():
            print(f"[FAIL] {p}: file not found")
            had_error = True
            continue
        try:
            kind, errs = _detect_and_validate(p)
        except Exception as exc:
            print(f"[FAIL] {p}: parse error: {exc}")
            had_error = True
            continue
        if errs:
            print(f"[FAIL] {p} ({kind}):")
            for e in errs:
                print(f"  - {e}")
            had_error = True
        else:
            print(f"[OK]   {p} ({kind})")
    return 1 if had_error else 0


def _cmd_info(_args: argparse.Namespace) -> int:
    print(f"RoofSim v{__version__}")
    print("Core engine mode: zero-torch stdlib compatible")
    print("Docs: docs/ARCHITECTURE.md | Multi-Agent Protocol: AGENTS.md")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="roofsim",
        description="RoofSim — Framework-agnostic LLM inference Roofline & DAG simulator",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show RoofSim version and architecture info")
    p_info.set_defaults(func=_cmd_info)

    p_val = sub.add_parser("validate", help="Validate SimGraph, hardware, deployment, or workload JSON files")
    p_val.add_argument("files", nargs="+", help="One or more JSON config paths to validate")
    p_val.set_defaults(func=_cmd_validate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
