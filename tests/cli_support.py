"""Shared helpers for the M1-05 CLI / exporter test suites (not a test module itself)."""

from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "src"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from roofsim.cli import main  # noqa: E402

GRAPHS = ROOT / "configs" / "graphs"
SAMPLE_GRAPH_NAMES = ("mini_dense_gqa", "mini_sparse_moe", "mini_mla_sparse")
HARDWARE = ROOT / "configs" / "hardware" / "cluster_b300_single_node.json"
DEPLOYMENT = ROOT / "configs" / "deployments" / "pd_dep4_megamoe.json"
WORKLOAD = ROOT / "configs" / "workloads" / "sweep_prefill_decode.json"


def graph_path(name: str = "mini_sparse_moe") -> Path:
    return GRAPHS / f"{name}.simgraph.json"


def base_args(graph: Path | str | None = None, *, hardware=HARDWARE, deployment=DEPLOYMENT,
              workload=WORKLOAD) -> list[str]:
    return [
        "--graph", str(graph or graph_path()),
        "--hardware", str(hardware),
        "--deployment", str(deployment),
        "--workload", str(workload),
    ]


def run_cli(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            code = main(argv)
        except SystemExit as exc:  # argparse usage errors
            code = int(exc.code or 0)
    return code, out.getvalue(), err.getvalue()


def load_json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
