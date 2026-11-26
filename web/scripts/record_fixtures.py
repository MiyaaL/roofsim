#!/usr/bin/env python3
"""Record real ``/api/v1`` responses as JSON fixtures for the web test suite.

Calls :func:`roofsim.api.create_app` through FastAPI's ``TestClient`` (no network,
no server process) and writes ``web/src/api/__fixtures__/<name>.json`` with
``{"request": {...}, "status": int, "body": ...}``. The Vitest suite types these
bodies against ``web/src/api/types.ts`` and replays them through the client, so a
change in the API response shape breaks the web tests instead of drifting silently.

Usage::

    PYTHONPATH=src python3 web/scripts/record_fixtures.py          # rewrite
    PYTHONPATH=src python3 web/scripts/record_fixtures.py --check  # exit 1 on drift

Requires the ``server`` extra plus ``httpx`` (``pip install -e ".[dev]"``).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

OUT_DIR = ROOT / "web" / "src" / "api" / "__fixtures__"
API = "/api/v1"

GRAPH = "mini_sparse_moe"
HARDWARE = "cluster_b300_single_node"
HARDWARE_MULTI = "cluster_multinode_roce"
DEPLOYMENT = "pd_dep4_megamoe"
WORKLOAD = "sweep_prefill_decode"
GROUP = {
    "group_id": "qkv_attn",
    "member_node_ids": ["dec_qkv_proj", "dec_gqa_attn"],
    "fusion_kind": "compute_hbm",
}

# Supernode created by the ``sglang_megamoe`` preset of DEPLOYMENT on GRAPH.
PRESET_GROUP = "dec_grouped_experts__megamoe"


def _client() -> Any:
    from fastapi.testclient import TestClient

    from roofsim.api import create_app

    return TestClient(create_app(static_dir=None), raise_server_exceptions=False)


def record() -> dict[str, Any]:
    c = _client()
    out: dict[str, Any] = {}

    def call(name: str, method: str, path: str, body: Any = None, keep_request: bool = True) -> Any:
        res = c.get(API + path) if method == "GET" else c.post(API + path, json=body)
        req: dict[str, Any] = {"method": method, "path": API + path}
        if keep_request and body is not None:
            req["body"] = body
        out[name] = {"request": req, "status": res.status_code, "body": res.json()}
        return res.json()

    call("health", "GET", "/health")
    call("meta", "GET", "/meta")
    call("samples", "GET", "/samples")
    graph = call("sample_graph", "GET", f"/samples/graphs/{GRAPH}")
    hw = call("sample_hardware", "GET", f"/samples/hardware/{HARDWARE}")
    call("sample_hardware_multinode", "GET", f"/samples/hardware/{HARDWARE_MULTI}")
    dep = call("sample_deployment", "GET", f"/samples/deployments/{DEPLOYMENT}")
    wl = call("sample_workload", "GET", f"/samples/workloads/{WORKLOAD}")
    sim = {"graph": graph, "hardware": hw, "deployment": dep, "workload": wl}

    # Request bodies that only repeat the sample documents are not stored again.
    call("validate_ok", "POST", "/validate", {"kind": "deployment", "document": dep}, keep_request=False)
    call("validate_invalid", "POST", "/validate", {"kind": "deployment", "document": {"roles": {}}})
    call("routes", "POST", "/hardware/routes",
         {"hardware": hw, "role_bindings": {r: v["node_bindings"] for r, v in dep["roles"].items()}},
         keep_request=False)
    call("routes_error", "POST", "/hardware/routes",
         {"hardware": hw, "role_bindings": {"decode": ["node-9:0-3"]}}, keep_request=False)
    call("lower_decode", "POST", "/graph/lower",
         {"graph": graph, "deployment": dep, "role": "decode", "hardware": hw}, keep_request=False)
    fused = call("fuse", "POST", "/graph/patch/fuse", {"graph": graph, "group": GROUP}, keep_request=False)
    call("unfuse", "POST", "/graph/patch/unfuse",
         {"graph": fused["graph"], "graph_patch": fused["graph_patch"], "group_id": GROUP["group_id"]},
         keep_request=False)
    call("apply", "POST", "/graph/patch/apply", {"graph": graph, "graph_patch": fused["graph_patch"]},
         keep_request=False)
    out["apply"]["request"]["graph_patch"] = fused["graph_patch"]
    unfuse_preset = {"schema_version": fused["graph_patch"]["schema_version"], "fusion_groups": [],
                     "unfuse": [PRESET_GROUP]}
    call("apply_unfuse_preset", "POST", "/graph/patch/apply",
         {"graph": graph, "graph_patch": unfuse_preset, "deployment": dep}, keep_request=False)
    out["apply_unfuse_preset"]["request"]["graph_patch"] = unfuse_preset
    call("apply_deployment_required", "POST", "/graph/patch/apply",
         {"graph": graph, "graph_patch": unfuse_preset}, keep_request=False)
    out["apply_deployment_required"]["request"]["graph_patch"] = unfuse_preset
    call("fuse_error", "POST", "/graph/patch/fuse",
         {"graph": graph, "group": {"group_id": "bad", "member_node_ids": ["no_such_node"]}},
         keep_request=False)
    call("expand", "POST", "/graph/expand", {"graph": graph}, keep_request=False)
    call("simulate", "POST", "/simulate", sim, keep_request=False)
    sweep_body = copy.deepcopy(sim) | {
        "scenario": "decode_32k_bs16",
        "params": {"batch_size_per_gpu": [1, 16], "roles.decode.ep": [4, 3]},
    }
    sweep = call("sweep", "POST", "/sweep", sweep_body, keep_request=False)
    # Keep the sweep fixture small: summary/ops are what the Studio renders.
    for rec in sweep["records"]:
        if rec.get("result"):
            rec["result"]["trace_events"] = []
    out["sweep"]["request"]["params"] = sweep_body["params"]
    out["sweep"]["request"]["scenario"] = sweep_body["scenario"]
    call("error_404", "GET", "/samples/graphs/does_not_exist")
    call("error_422", "POST", "/simulate", {"graph": {"graph_id": "x"}})
    call("error_400_unbound", "POST", "/simulate",
         copy.deepcopy(sim) | {"graph": {**graph, "symbolic_dims": {**graph["symbolic_dims"], "H": "H"}}},
         keep_request=False)
    return out


# ``/health`` and ``/meta`` echo ``roofsim.__version__``; a version bump alone is not drift.
VERSIONED = ("health", "meta")


# The 422 ``details`` are pydantic's error list, whose wording varies across pydantic
# releases; only the contract part (type, message, failing locations) is compared.
PYDANTIC_DETAILS = ("error_422",)


def _comparable(name: str, text: str) -> Any:
    obj = json.loads(text)
    body = obj.get("body")
    if name in VERSIONED and isinstance(body, dict):
        body.pop("version", None)
    if name in PYDANTIC_DETAILS and isinstance(body, dict) and isinstance(body.get("error"), dict):
        err = body["error"]
        err["details"] = sorted(tuple(d.get("loc", ())) for d in err.get("details") or [])
    return obj


def _dump(obj: Any) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 when committed fixtures drift")
    args = ap.parse_args(argv)
    fixtures = record()
    drift = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, payload in fixtures.items():
        path = OUT_DIR / f"{name}.json"
        text = _dump(payload)
        if args.check:
            if not path.is_file() or _comparable(name, path.read_text(encoding="utf-8")) != _comparable(name, text):
                drift.append(path.name)
        else:
            path.write_text(text, encoding="utf-8")
    if args.check:
        stale = sorted(p.name for p in OUT_DIR.glob("*.json") if p.stem not in fixtures)
        drift += stale
        if drift:
            print("web API fixtures drifted: " + ", ".join(drift), file=sys.stderr)
            print("regenerate: PYTHONPATH=src python3 web/scripts/record_fixtures.py", file=sys.stderr)
            return 1
        print(f"{len(fixtures)} web API fixtures up to date")
        return 0
    print(f"wrote {len(fixtures)} fixtures to {OUT_DIR.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
