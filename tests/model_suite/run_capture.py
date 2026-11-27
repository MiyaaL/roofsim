"""Subprocess entry point: capture model-suite families to JSON.

Usage::

    python tests/model_suite/run_capture.py --framework sglang --family <id> [--family ...] --out <dir>
    python tests/model_suite/run_capture.py --framework sglang --scaling --out <dir>
    python tests/model_suite/run_capture.py --framework sglang --config <model>/config.json --out <dir>

Writes ``<dir>/<family>.capture.json`` (see ``sglang_harness.capture_family``)
or, for ``--scaling``, ``<dir>/scaling.json`` with the reduced and full-size
captures.  A family that fails writes ``{"error": ..., "traceback": ...}`` so
the caller can report it instead of silently skipping.  ``--config`` captures
an arbitrary HuggingFace ``config.json`` (e.g. a real checkpoint's, for the
online-hook comparison of Issue #61) to ``<dir>/<config id>.capture.json``.  Must run in a fresh
interpreter (SGLang reads platform flags at import time).
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for _p in (str(ROOT / "src"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import manifest  # noqa: E402


def _harness(framework: str):  # noqa: ANN202 - module object
    if framework == "sglang":
        import sglang_harness

        sglang_harness.configure_environment()
        return sglang_harness
    if framework == "vllm":
        import vllm_harness

        vllm_harness.configure_environment()
        return vllm_harness
    raise SystemExit(f"unknown framework {framework!r}")


def _write(path: Path, doc: object) -> None:
    path.write_text(json.dumps(doc), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", default="sglang")
    parser.add_argument("--family", action="append", default=[])
    parser.add_argument("--scaling", action="store_true")
    parser.add_argument("--config", action="append", default=[], help="HuggingFace config.json to capture")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    doc = manifest.load(args.framework)
    harness = _harness(args.framework)
    for fid in args.family:
        family = manifest.family(doc, fid)
        try:
            result = harness.capture_family(family, doc["capture"])
        except Exception as exc:  # noqa: BLE001 - reported to the parent test
            result = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        _write(out / f"{fid}.capture.json", result)
    for path in args.config:
        config = json.loads(Path(path).read_text(encoding="utf-8"))
        cid = Path(path).resolve().parent.name or "config"
        family = {"id": cid, "model_class": (config.get("architectures") or ["?"])[0], "config": config}
        try:
            result = harness.capture_family(family, doc["capture"])
        except Exception as exc:  # noqa: BLE001
            result = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        _write(out / f"{cid}.capture.json", result)
    if args.scaling:
        spec = doc["scaling_check"]
        base = manifest.family(doc, spec["family"])
        result = {}
        try:
            for label in ("reduced", "full"):
                family = dict(base)
                family["config"] = {**base["config"], **spec[f"{label}_config_overrides"]}
                family["id"] = f"{base['id']}_{label}"
                result[label] = harness.capture_family(family, doc["capture"], fold_layers=True)
        except Exception as exc:  # noqa: BLE001
            result = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        _write(out / "scaling.json", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
