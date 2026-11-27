"""Cross-framework consistency of model-suite captures (torch-free, Issue #58).

SGLang and vLLM cannot be imported in one process / environment, so the
comparison works on capture documents (``run_capture.py`` JSON).  Each
capture is reduced to a small per-phase :func:`summarize` record:

* ``weight_bytes`` -- bytes of weights read per step (layer groups expanded);
* ``param_bytes`` -- bytes of every registered parameter of the runtime model;
* ``ops`` -- counts of ``attention`` / ``gemm_w`` (GEMMs with weights) /
  ``moe_router`` / ``moe_fused`` / ``lm_head`` / ``norm`` / ``embedding``,
  layer groups expanded;
* ``block_ops`` -- the same counts inside the largest folded group (one
  repeated block), and ``repeats`` -- every folded group's ``repeat``.

:func:`compare` lists every difference.  ``param_bytes`` differences are
reported apart (:func:`param_notes`): runtimes may keep load-time re-laid-out
copies of a weight as registered parameters (vLLM's MLA ``W_UK_T`` /
``W_UV``) or as plain tensors (SGLang's ``w_kc`` / ``w_vc``), while the bytes
read per step are identical.

The SGLang reference summary is committed (``SGLANG_REFERENCE``); the SGLang
suite keeps it current and the vLLM suite compares against it.  Regenerate::

    <roofsim-dev python> tests/model_suite/cross_framework.py summarize --framework sglang \\
        --captures <dir with sglang *.capture.json> --out tests/model_suite/sglang_reference_summary.json
    <any python> tests/model_suite/cross_framework.py compare --a <summary or capture dir> --b <...>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from roofsim.ir.simgraph import OpType, SimGraph  # noqa: E402

SGLANG_REFERENCE = HERE / "sglang_reference_summary.json"
SUMMARY_SCHEMA = "roofsim.model_suite.summary/v1"
COUNTED = ("attention", "gemm_w", "moe_router", "moe_fused", "lm_head", "norm", "embedding")


def _kind(node: Any) -> str:
    if node.op_type is OpType.GEMM and node.weights:
        return "gemm_w"
    return node.op_type.value


def summarize_graph(graph: SimGraph) -> dict[str, Any]:
    ops: Counter[str] = Counter()
    for n in graph.nodes:
        ops[_kind(n)] += graph.effective_repeat(n)
    block: Counter[str] = Counter()
    if graph.layer_groups:
        members = {g.group_id: sum(1 for n in graph.nodes if n.layer_group_id == g.group_id) for g in graph.layer_groups}
        largest = max(graph.layer_groups, key=lambda g: (g.repeat * members[g.group_id], g.group_id))
        block.update(_kind(n) for n in graph.nodes if n.layer_group_id == largest.group_id)
    return {
        "weight_bytes": float(sum(w.nbytes() * graph.effective_repeat(n) for n in graph.nodes for w in n.weights)),
        "ops": {k: ops[k] for k in COUNTED},
        "block_ops": {k: block[k] for k in COUNTED},
        "repeats": sorted(g.repeat for g in graph.layer_groups),
    }


def summarize(capture: Mapping[str, Any]) -> dict[str, Any]:
    """Per-phase summary of one ``*.capture.json`` document (``{"error": ...}`` passes through)."""
    if "error" in capture:
        return {"error": capture["error"]}
    return {
        "model_class": capture["model_class"],
        "param_bytes": capture["param_bytes"],
        "phases": {ph: summarize_graph(SimGraph.from_dict(e["graph"])) for ph, e in sorted(capture["phases"].items())},
    }


def compare(a: Mapping[str, Any], b: Mapping[str, Any], labels: tuple[str, str] = ("a", "b")) -> list[str]:
    """Structural differences between two family summaries (empty == consistent)."""
    la, lb = labels
    for side, label in ((a, la), (b, lb)):
        if "error" in side:
            return [f"{label} capture failed: {side['error']}"]
    errors = []
    if a["model_class"] != b["model_class"]:
        errors.append(f"model_class {la}={a['model_class']} {lb}={b['model_class']}")
    for phase in sorted(set(a["phases"]) | set(b["phases"])):
        pa, pb = a["phases"].get(phase), b["phases"].get(phase)
        if pa is None or pb is None:
            errors.append(f"{phase}: captured only by {la if pb is None else lb}")
            continue
        if pa["weight_bytes"] != pb["weight_bytes"]:
            errors.append(f"{phase}: weight bytes {la}={pa['weight_bytes']:.0f} {lb}={pb['weight_bytes']:.0f}")
        for key in ("ops", "block_ops"):
            for op in COUNTED:
                if pa[key].get(op, 0) != pb[key].get(op, 0):
                    errors.append(f"{phase}: {key}.{op} {la}={pa[key].get(op, 0)} {lb}={pb[key].get(op, 0)}")
        if pa["repeats"] != pb["repeats"]:
            errors.append(f"{phase}: folded repeats {la}={pa['repeats']} {lb}={pb['repeats']}")
    return errors


def param_notes(a: Mapping[str, Any], b: Mapping[str, Any], labels: tuple[str, str] = ("a", "b")) -> list[str]:
    """Registered-parameter byte differences (explained in ``docs/MODEL_SUITE.md``, not structural)."""
    if "error" in a or "error" in b or a["param_bytes"] == b["param_bytes"]:
        return []
    return [f"param bytes {labels[0]}={a['param_bytes']} {labels[1]}={b['param_bytes']} "
            f"(delta {b['param_bytes'] - a['param_bytes']:+d})"]


def load_summaries(path: Path) -> dict[str, Any]:
    """A summary file, or a directory of ``<family>.capture.json`` documents."""
    if path.is_dir():
        return {p.name[: -len(".capture.json")]: summarize(json.loads(p.read_text(encoding="utf-8")))
                for p in sorted(path.glob("*.capture.json"))}
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != SUMMARY_SCHEMA:
        raise ValueError(f"{path}: not a {SUMMARY_SCHEMA} document")
    return dict(doc["families"])


def summary_document(framework: str, tested_with: Mapping[str, str], families: Mapping[str, Any]) -> dict[str, Any]:
    return {"schema": SUMMARY_SCHEMA, "framework": framework, "tested_with": dict(tested_with),
            "families": dict(sorted(families.items()))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--framework", required=True)
    s.add_argument("--captures", required=True, type=Path)
    s.add_argument("--out", required=True, type=Path)
    c = sub.add_parser("compare")
    c.add_argument("--a", required=True, type=Path)
    c.add_argument("--b", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.cmd == "summarize":
        sys.path.insert(0, str(HERE))
        import manifest

        doc = summary_document(args.framework, manifest.load(args.framework).get("tested_with", {}),
                               load_summaries(args.captures))
        args.out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return 0
    a, b = load_summaries(args.a), load_summaries(args.b)
    status = 0
    for fid in sorted(set(a) & set(b)):
        diffs = compare(a[fid], b[fid], ("a", "b"))
        notes = param_notes(a[fid], b[fid], ("a", "b"))
        print(f"{fid}: {'consistent' if not diffs else 'DIFFERENT'}")
        for line in diffs + notes:
            print(f"  - {line}")
        status |= bool(diffs)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
