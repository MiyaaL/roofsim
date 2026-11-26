"""RoofSim CLI entry point.

Commands: ``info``, ``validate``, ``simulate``, ``sweep``.

``simulate`` / ``sweep`` exit codes: ``0`` ok, ``1`` simulation / validation
error (invalid documents, ``simulate_step`` failure, or *every* sweep point
failed), ``2`` usage error (missing file, unknown scenario / role, unbound
symbol, bad ``--param`` / ``--bind`` / ``--format``).  Metric formulas are
documented in :mod:`roofsim.engine.sweep`.
"""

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
    return _detect_from_data(data)


def _detect_from_data(data: dict[str, Any]) -> tuple[str, list[str]]:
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


# --------------------------------------------------------------------------- #
# simulate / sweep                                                            #
# --------------------------------------------------------------------------- #
EXIT_OK, EXIT_SIM_ERROR, EXIT_USAGE = 0, 1, 2
DEFAULT_FORMATS = ("table",)


class _CliError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def _load_json_file(raw: str, what: str) -> dict[str, Any]:
    p = Path(raw)
    if not p.is_file():
        raise _CliError(EXIT_USAGE, f"{what} file not found: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _CliError(EXIT_SIM_ERROR, f"cannot parse {what} {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise _CliError(EXIT_SIM_ERROR, f"{what} {p} must be a JSON object")
    return data


def _check_kind(data: dict[str, Any], expected: str, raw: str) -> None:
    kind, errs = _detect_from_data(data)
    if kind != expected:
        raise _CliError(EXIT_SIM_ERROR, f"{raw}: expected a {expected} document, got {kind}")
    if errs:
        raise _CliError(EXIT_SIM_ERROR, f"{raw} ({kind}) is invalid: " + "; ".join(errs))


def _parse_formats(raw: str) -> list[str]:
    from roofsim.exporters import EXPORTERS

    fmts = [f.strip() for f in raw.split(",") if f.strip()]
    bad = [f for f in fmts if f not in EXPORTERS]
    if not fmts or bad:
        raise _CliError(
            EXIT_USAGE, f"unknown --format {', '.join(bad) or raw!r}; choose from {', '.join(EXPORTERS)}"
        )
    return list(dict.fromkeys(fmts))


def _parse_binds(specs: list[str] | None) -> dict[str, int]:
    out: dict[str, int] = {}
    for spec in specs or []:
        key, sep, val = spec.partition("=")
        key = key.strip()
        if not sep or not key.isidentifier():
            raise _CliError(EXIT_USAGE, f"bad --bind {spec!r}: expected SYM=INT")
        try:
            out[key] = int(val)
        except ValueError:
            raise _CliError(EXIT_USAGE, f"bad --bind {spec!r}: {val!r} is not an integer") from None
    return out


def _load_inputs(args: argparse.Namespace) -> tuple[Any, Any, dict[str, Any], dict[str, Any]]:
    g_data = _load_json_file(args.graph, "graph")
    h_data = _load_json_file(args.hardware, "hardware")
    d_data = _load_json_file(args.deployment, "deployment")
    w_data = _load_json_file(args.workload, "workload")
    _check_kind(g_data, "simgraph", args.graph)
    _check_kind(h_data, "cluster_hardware", args.hardware)
    _check_kind(d_data, "deployment", args.deployment)
    _check_kind(w_data, "workload", args.workload)
    return SimGraph.from_dict(g_data), ClusterTopology.from_dict(h_data), d_data, w_data


def _emit(records: list[Any], formats: list[str], out_dir: str | None) -> None:
    from roofsim.exporters import EXPORTERS
    from roofsim.exporters.table import render

    if "table" in formats:
        print(render(records), end="")
    files = [f for f in formats if f != "table" or out_dir]
    if not files:
        return
    if not out_dir:
        raise _CliError(EXIT_USAGE, f"--format {','.join(files)} requires --out DIR")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in files:
        fn, name = EXPORTERS[f]
        path = fn(records, out / name)
        print(f"[out] {f}: {path}")


def _run_guarded(fn: Any, args: argparse.Namespace) -> int:
    from roofsim.engine.sweep import UsageError

    try:
        return int(fn(args))
    except _CliError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.code
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except (ValueError, KeyError, ZeroDivisionError) as exc:
        print(f"error: simulation failed: {exc}", file=sys.stderr)
        return EXIT_SIM_ERROR


def _simulate(args: argparse.Namespace) -> int:
    from roofsim.engine.sweep import select_scenarios, simulate_scenario

    formats = _parse_formats(args.format)
    binds = _parse_binds(args.bind)
    graph, topo, dep, wl = _load_inputs(args)
    records = [
        simulate_scenario(
            graph, topo, dep, sc, role=args.role, mode=args.mode, binds=binds, pricing=wl.get("pricing")
        )
        for sc in select_scenarios(wl, args.scenario)
    ]
    _emit(records, formats, args.out)
    return EXIT_OK


def _sweep(args: argparse.Namespace) -> int:
    from roofsim.engine.sweep import STATUS_OK, build_sweep_params, run_sweep, select_scenarios

    formats = _parse_formats(args.format)
    binds = _parse_binds(args.bind)
    graph, topo, dep, wl = _load_inputs(args)
    params = build_sweep_params(args.param or [], graph, dep)
    scenarios = select_scenarios(wl, args.scenario)
    records = run_sweep(
        graph, topo, dep, scenarios, params, role=args.role, mode=args.mode, binds=binds,
        pricing=wl.get("pricing"),
    )
    _emit(records, formats, args.out)
    n_ok = sum(r.status == STATUS_OK for r in records)
    print(f"[sweep] {len(records)} point(s): {n_ok} ok, {len(records) - n_ok} error")
    return EXIT_OK if n_ok else EXIT_SIM_ERROR


def _cmd_simulate(args: argparse.Namespace) -> int:
    return _run_guarded(_simulate, args)


def _cmd_sweep(args: argparse.Namespace) -> int:
    return _run_guarded(_sweep, args)


def _add_sim_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--graph", required=True, help="SimGraph (.simgraph.json)")
    p.add_argument("--hardware", required=True, help="cluster_hardware JSON")
    p.add_argument("--deployment", required=True, help="deployment JSON")
    p.add_argument("--workload", required=True, help="workload JSON")
    p.add_argument("--scenario", default=None, help="Only simulate this scenario (default: all)")
    p.add_argument("--role", default=None, help="Deployment role (default: role named like the phase)")
    p.add_argument("--mode", choices=("roofline_ideal", "calibrated"), default=None,
                   help="Cost-model mode (default: roofline_ideal)")
    p.add_argument("--bind", action="append", metavar="SYM=INT", help="Bind/override a symbol (repeatable)")
    p.add_argument("--out", default=None, metavar="DIR", help="Output directory for file formats")
    p.add_argument("--format", default=",".join(DEFAULT_FORMATS),
                   help="Comma list of table,json,csv,perfetto,xlsx,html (default: table)")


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

    p_sim = sub.add_parser("simulate", help="Simulate one step per (scenario, role)")
    _add_sim_args(p_sim)
    p_sim.set_defaults(func=_cmd_simulate)

    p_sw = sub.add_parser("sweep", help="Cartesian parameter sweep over scenarios / deployment / symbols")
    _add_sim_args(p_sw)
    p_sw.add_argument("--param", action="append", metavar="KEY=v1,v2,...",
                      help="Sweep axis: batch_size_per_gpu|context_len|new_input_len, "
                           "roles.<role>.<field>, fusions.<field>, or a graph symbol (repeatable)")
    p_sw.set_defaults(func=_cmd_sweep)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
