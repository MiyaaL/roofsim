"""RoofSim CLI entry point.

Commands: ``info``, ``validate``, ``simulate``, ``sweep``, ``des``, ``serve``.

``simulate`` / ``sweep`` exit codes: ``0`` ok, ``1`` simulation / validation
error (invalid documents, ``simulate_step`` failure, or *every* sweep point
failed), ``2`` usage error (missing file, unknown scenario / role, unbound
symbol, bad ``--param`` / ``--bind`` / ``--format``).  ``serve`` exits ``2`` when
the optional ``server`` extra (FastAPI / uvicorn) is not installed.  Metric formulas are
documented in :mod:`roofsim.engine.sweep`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from roofsim import __version__
from roofsim.api.documents import detect_document
from roofsim.hardware.topology import ClusterTopology
from roofsim.ir.simgraph import SimGraph


def _detect_and_validate(path: Path) -> tuple[str, list[str]]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return _detect_from_data(data)


#: Shared with the HTTP API (:mod:`roofsim.api.documents`) so both detect identically.
_detect_from_data = detect_document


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
    from roofsim.api.service import simulate_records

    formats = _parse_formats(args.format)
    binds = _parse_binds(args.bind)
    graph, topo, dep, wl = _load_inputs(args)
    records = simulate_records(
        graph, topo, dep, wl, scenario=args.scenario, role=args.role, mode=args.mode, binds=binds
    )
    _emit(records, formats, args.out)
    return EXIT_OK


def _sweep(args: argparse.Namespace) -> int:
    from roofsim.api.service import sweep_records
    from roofsim.engine.sweep import STATUS_OK

    formats = _parse_formats(args.format)
    binds = _parse_binds(args.bind)
    graph, topo, dep, wl = _load_inputs(args)
    records = sweep_records(
        graph, topo, dep, wl, args.param or [], scenario=args.scenario, role=args.role,
        mode=args.mode, binds=binds,
    )
    _emit(records, formats, args.out)
    n_ok = sum(r.status == STATUS_OK for r in records)
    print(f"[sweep] {len(records)} point(s): {n_ok} ok, {len(records) - n_ok} error")
    return EXIT_OK if n_ok else EXIT_SIM_ERROR


def _cmd_simulate(args: argparse.Namespace) -> int:
    return _run_guarded(_simulate, args)


def _cmd_sweep(args: argparse.Namespace) -> int:
    return _run_guarded(_sweep, args)


def _parse_list(raw: str | None, cast: Any, flag: str) -> list[Any] | None:
    if raw is None:
        return None
    try:
        vals = [cast(v) for v in raw.split(",") if v.strip()]
    except ValueError:
        raise _CliError(EXIT_USAGE, f"bad {flag} {raw!r}") from None
    if not vals or any(v <= 0 for v in vals):
        raise _CliError(EXIT_USAGE, f"bad {flag} {raw!r}: expected positive values")
    return vals


def _des(args: argparse.Namespace) -> int:
    from roofsim.des import build_from_documents, run_sweep
    from roofsim.des.export import DES_EXPORTERS, render

    fmts = [f.strip() for f in args.format.split(",") if f.strip()]
    bad = [f for f in fmts if f not in DES_EXPORTERS]
    if not fmts or bad:
        raise _CliError(EXIT_USAGE, f"unknown --format {', '.join(bad) or args.format!r}; "
                                    f"choose from {', '.join(DES_EXPORTERS)}")
    fmts = list(dict.fromkeys(fmts))
    files = [f for f in fmts if f != "table" or args.out]
    if files and not args.out:
        raise _CliError(EXIT_USAGE, f"--format {','.join(files)} requires --out DIR")
    concurrency = _parse_list(args.concurrency, int, "--concurrency")
    rates = _parse_list(args.rate, float, "--rate")
    if concurrency and rates:
        raise _CliError(EXIT_USAGE, "--concurrency and --rate are mutually exclusive")
    if args.requests is not None and args.requests < 1:
        raise _CliError(EXIT_USAGE, "--requests must be >= 1")
    if args.duration is not None and not args.duration > 0:
        raise _CliError(EXIT_USAGE, "--duration must be > 0")
    if args.warmup < 0:
        raise _CliError(EXIT_USAGE, "--warmup must be >= 0")
    graph, topo, dep, wl = _load_inputs(args)
    try:
        config, oracle, spec = build_from_documents(
            graph, topo, dep, wl, scenario=args.scenario, role=args.role, cost_mode=args.mode,
            bucket_bits=None if args.bucket_bits < 0 else args.bucket_bits,
            distribution=args.size_dist, jitter=args.size_jitter,
        )
    except LookupError as exc:
        raise _CliError(EXIT_USAGE, str(exc).strip("'\"")) from exc
    doc, runs = run_sweep(
        config, oracle, spec, concurrencies=concurrency, rates=rates, requests=args.requests,
        duration=args.duration, seed=args.seed, warmup=args.warmup,
        record_trace="perfetto" in fmts,
    )
    if "table" in fmts:
        print(render(doc), end="")
    if files:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        for f in files:
            fn, name = DES_EXPORTERS[f]
            print(f"[out] {f}: {fn(doc, out / name, runs)}")
    return EXIT_OK


def _cmd_des(args: argparse.Namespace) -> int:
    return _run_guarded(_des, args)


def _cmd_serve(args: argparse.Namespace) -> int:
    from roofsim.api import SERVER_EXTRA_HINT, server_available

    # Pure argument validation first: needs no server dependencies.
    static = Path(args.static) if args.static else None
    if static is not None and not static.is_dir():
        print(f"error: --static directory not found: {static}", file=sys.stderr)
        return EXIT_USAGE
    if not server_available(require_uvicorn=True):
        print(f"error: roofsim serve needs the optional server extra: {SERVER_EXTRA_HINT}", file=sys.stderr)
        return EXIT_USAGE
    import uvicorn

    from roofsim.api import DEV_CORS_ORIGINS, create_app

    app = create_app(static_dir=static, cors_origins=list(DEV_CORS_ORIGINS) if args.dev else None)
    print(f"[serve] RoofSim API on http://{args.host}:{args.port}/api/docs", file=sys.stderr)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return EXIT_OK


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

    p_des = sub.add_parser("des", help="Request-level discrete-event simulation (TTFT / TPOT sweep, SLO)")
    for flag, hlp in (("--graph", "SimGraph (.simgraph.json)"), ("--hardware", "cluster_hardware JSON"),
                      ("--deployment", "deployment JSON"), ("--workload", "workload JSON")):
        p_des.add_argument(flag, required=True, help=hlp)
    p_des.add_argument("--scenario", default=None, help="Workload scenario (default: first)")
    p_des.add_argument("--role", default=None, help="Pool role in colocated mode (default: first role)")
    p_des.add_argument("--mode", choices=("roofline_ideal", "calibrated"), default=None,
                       help="Cost-model mode (default: roofline_ideal)")
    p_des.add_argument("--concurrency", default=None, metavar="C1,C2,...",
                       help="Closed-loop client counts (default: scenario concurrency_list, else 1)")
    p_des.add_argument("--rate", default=None, metavar="R1,R2,...",
                       help="Open-loop Poisson arrival rates in req/s (instead of --concurrency)")
    p_des.add_argument("--duration", type=float, default=None, metavar="S",
                       help="Simulated horizon in seconds (no arrivals after it)")
    p_des.add_argument("--requests", type=int, default=None, metavar="N",
                       help="Requests issued per point (default: max(200, 10 x concurrency) "
                            "when --duration is not given)")
    p_des.add_argument("--seed", type=int, default=0, help="RNG seed (default: 0)")
    p_des.add_argument("--warmup", type=int, default=0, metavar="N",
                       help="Exclude the first N requests from the statistics")
    p_des.add_argument("--size-dist", choices=("fixed", "uniform", "exponential"), default="fixed",
                       help="Seeded request-size distribution around the scenario sizes")
    p_des.add_argument("--size-jitter", type=float, default=0.0, metavar="F",
                       help="Relative half-width of the uniform size distribution")
    p_des.add_argument("--bucket-bits", type=int, default=6, metavar="K",
                       help="Oracle memo grid: 2^K buckets per octave (<0 = exact, default 6)")
    p_des.add_argument("--out", default=None, metavar="DIR", help="Output directory for file formats")
    p_des.add_argument("--format", default="table", help="Comma list of table,json,csv,perfetto (default: table)")
    p_des.set_defaults(func=_cmd_des)

    p_srv = sub.add_parser("serve", help="Serve the headless HTTP API (needs roofsim[server])")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind address (default: loopback only)")
    p_srv.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    p_srv.add_argument("--static", default=None, metavar="DIR",
                       help="Static GUI bundle to mount at / (default: web/dist if present)")
    p_srv.add_argument("--dev", action="store_true",
                       help="Allow CORS from the Vite dev server (http://localhost:5173)")
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
