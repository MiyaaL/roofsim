"""Shared helpers for the M3-01 API test suites (not a test module itself)."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "src"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cli_support import (  # noqa: E402,F401
    DEPLOYMENT,
    HARDWARE,
    WORKLOAD,
    base_args,
    graph_path,
    run_cli,
)


def _has(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


HAS_SERVER = all(_has(m) for m in ("fastapi", "pydantic", "httpx"))
SKIP_REASON = "fastapi/pydantic/httpx not installed (pip install roofsim[server] httpx)"
HAS_UVICORN = HAS_SERVER and _has("uvicorn")
UVICORN_SKIP_REASON = "fastapi/httpx/uvicorn not installed (pip install roofsim[server] httpx)"
API = "/api/v1"


def load(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sim_body(graph: str = "mini_sparse_moe", **extra) -> dict:
    body = {
        "graph": load(graph_path(graph)),
        "hardware": load(HARDWARE),
        "deployment": load(DEPLOYMENT),
        "workload": load(WORKLOAD),
    }
    body.update(extra)
    return body


def cli_json_records(argv: list[str]) -> list[dict]:
    """Run the CLI with ``--format json`` and return its ``records``."""
    with tempfile.TemporaryDirectory() as d:
        code, _out, err = run_cli([*argv, "--format", "json", "--out", d])
        assert code in (0, 1), err
        return load(Path(d) / "results.json")["records"]


def client(**kwargs):
    from fastapi.testclient import TestClient

    from roofsim.api import create_app

    return TestClient(create_app(**kwargs), raise_server_exceptions=False)
