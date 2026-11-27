"""Model-suite manifest loading and torch-free validation (Issue #34).

Manifests live in ``configs/model_suite/<framework>.json``.  This module is
pure standard library so the manifest format is checked in CI (no torch).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
MANIFEST_DIR = ROOT / "configs" / "model_suite"
SCHEMA_TAG = "roofsim.model_suite/v1"
STRUCTURES = ("dense_gqa", "sparse_moe", "mla_moe", "vlm")
REQUIRED_STRUCTURES = frozenset(STRUCTURES)
FAMILY_KEYS = {"id", "structure", "model_class", "notes", "config", "expected", "unmapped_allow_list", "inputs"}
EXPECTED_KEYS = {
    "num_layers", "repeated_layers", "layer_period", "vision_layers", "attention_kind", "num_q_heads", "num_kv_heads",
    "op_types", "moe", "top_k", "n_experts", "tied_embeddings", "vision_prefix",
}
OP_TYPES = {
    "gemm", "grouped_gemm", "attention", "sparse_indexer", "moe_router", "moe_fused", "norm",
    "activation", "elementwise", "embedding", "lm_head", "collective", "kv_transfer",
    "memory_prefetch", "fused_supernode", "custom",
}


def manifest_path(framework: str) -> Path:
    return MANIFEST_DIR / f"{framework}.json"


def load(framework: str) -> dict[str, Any]:
    return json.loads(manifest_path(framework).read_text(encoding="utf-8"))


def family(doc: Mapping[str, Any], family_id: str) -> dict[str, Any]:
    for fam in doc["families"]:
        if fam["id"] == family_id:
            return dict(fam)
    raise KeyError(f"unknown family {family_id!r}")


def family_ids(doc: Mapping[str, Any]) -> list[str]:
    return [f["id"] for f in doc["families"]]


def validate(doc: Mapping[str, Any], *, require_structures: bool | None = None) -> list[str]:
    """Return manifest format errors (empty list == valid).

    ``require_structures`` (default: on unless the manifest says
    ``"verified": false``) demands the four structural classes.
    """
    errors: list[str] = []
    if require_structures is None:
        require_structures = doc.get("verified", True) is not False
    if doc.get("schema") != SCHEMA_TAG:
        errors.append(f"schema must be {SCHEMA_TAG!r}")
    for key in ("framework", "capture", "simulation", "families"):
        if key not in doc:
            errors.append(f"missing top-level key {key!r}")
    if errors:
        return errors
    cap = doc["capture"]
    dims = cap.get("dynamic_dims", {})
    for inp in ("input_ids", "kv_context"):
        if inp not in dims:
            errors.append(f"capture.dynamic_dims missing {inp!r}")
    symbols = {v for spec in dims.values() for v in spec.values()}
    if not {"B", "S_new", "S_ctx"} <= symbols:
        errors.append("capture.dynamic_dims must bind B, S_new and S_ctx")
    for sym in ("B", "S_new", "S_ctx"):
        if not isinstance(cap.get("example_sizes", {}).get(sym), int):
            errors.append(f"capture.example_sizes.{sym} must be an int")
    if set(cap.get("phases", [])) - {"prefill", "decode"} or not cap.get("phases"):
        errors.append("capture.phases must be a non-empty subset of prefill/decode")
    sim = doc["simulation"]
    for key in ("chips", "presets", "strategies", "points"):
        if not sim.get(key):
            errors.append(f"simulation.{key} must be non-empty")
    seen: set[str] = set()
    for fam in doc["families"]:
        fid = fam.get("id", "<missing id>")
        where = f"family {fid!r}"
        unknown = set(fam) - FAMILY_KEYS
        if unknown:
            errors.append(f"{where}: unknown keys {sorted(unknown)}")
        for key in ("id", "structure", "model_class", "config", "expected", "unmapped_allow_list"):
            if key not in fam:
                errors.append(f"{where}: missing {key!r}")
        if fid in seen:
            errors.append(f"{where}: duplicate id")
        seen.add(fid)
        if fam.get("structure") not in STRUCTURES:
            errors.append(f"{where}: structure must be one of {STRUCTURES}")
        cfg = fam.get("config", {})
        if fam.get("model_class") not in (cfg.get("architectures") or []):
            errors.append(f"{where}: model_class must appear in config.architectures")
        exp = fam.get("expected", {})
        unknown = set(exp) - EXPECTED_KEYS
        if unknown:
            errors.append(f"{where}: unknown expected keys {sorted(unknown)}")
        if not isinstance(exp.get("num_layers"), int) or exp.get("num_layers", 0) < 2:
            errors.append(f"{where}: expected.num_layers must be an int >= 2 (folding needs repeats)")
        bad_ops = set(exp.get("op_types", [])) - OP_TYPES
        if bad_ops:
            errors.append(f"{where}: unknown op types {sorted(bad_ops)}")
        if exp.get("moe") and not {"top_k", "n_experts"} <= set(exp):
            errors.append(f"{where}: MoE families must declare expected.top_k and n_experts")
        allow = fam.get("unmapped_allow_list", {})
        if not isinstance(allow, Mapping):
            errors.append(f"{where}: unmapped_allow_list must be an object")
        else:
            for op, reason in allow.items():
                if not isinstance(reason, str) or len(reason.strip()) < 10:
                    errors.append(f"{where}: allow-listed op {op!r} needs a written justification")
        if fam.get("structure") == "vlm" and not (fam.get("inputs") or {}).get("pixel_values"):
            errors.append(f"{where}: VLM families must declare inputs.pixel_values")
    if require_structures:
        missing = REQUIRED_STRUCTURES - {f.get("structure") for f in doc["families"]}
        if missing:
            errors.append(f"manifest misses required structures {sorted(missing)}")
    scaling = doc.get("scaling_check")
    if scaling is not None:
        if scaling.get("family") not in seen:
            errors.append("scaling_check.family must name a family")
        for key in ("reduced_config_overrides", "full_config_overrides"):
            if not isinstance(scaling.get(key), Mapping):
                errors.append(f"scaling_check.{key} must be an object")
    for item in doc.get("not_supported", []):
        if not item.get("reason") or not item.get("family"):
            errors.append("not_supported entries need 'family' and 'reason'")
    return errors


__all__ = [
    "MANIFEST_DIR",
    "REQUIRED_STRUCTURES",
    "SCHEMA_TAG",
    "STRUCTURES",
    "family",
    "family_ids",
    "load",
    "manifest_path",
    "validate",
]
