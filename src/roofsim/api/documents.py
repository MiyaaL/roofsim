"""Document detection / validation and the bundled-resource catalogue (pure stdlib).

Shared by ``roofsim validate`` / ``simulate`` / ``sweep`` and the HTTP API so both
front-ends detect and validate v0.1 documents identically.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from roofsim.hardware.topology import ClusterTopology
from roofsim.ir.simgraph import SimGraph

DOCUMENT_KINDS = ("simgraph", "cluster_hardware", "deployment", "workload")


class DocumentError(ValueError):
    """A request / CLI document is of the wrong kind, invalid, or not allowed."""

    def __init__(self, message: str, details: Any = None) -> None:
        super().__init__(message)
        self.details = details


def detect_document(data: Mapping[str, Any]) -> tuple[str, list[str]]:
    """Return ``(kind, errors)`` for a parsed RoofSim JSON document.

    May raise (``KeyError`` / ``TypeError`` / ``ValueError``) when the document is
    too malformed to even build the dataclass; callers report that as a parse error.
    """
    if "cluster_id" in data and "chip_profiles" in data:
        topo = ClusterTopology.from_dict(dict(data))
        return "cluster_hardware", topo.validate()
    if "graph_id" in data and "nodes" in data and "edges" in data:
        graph = SimGraph.from_dict(dict(data))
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


def validate_document(data: Any, kind: str | None = None) -> dict[str, Any]:
    """``{"kind", "valid", "errors"}`` -- ``valid`` iff ``roofsim validate`` prints ``[OK]``."""
    if not isinstance(data, Mapping):
        return {"kind": "unknown", "valid": False, "errors": ["document must be a JSON object"]}
    try:
        detected, errors = detect_document(data)
    except Exception as exc:  # same as the CLI: any construction failure is a parse error
        return {"kind": "unknown", "valid": False, "errors": [f"parse error: {exc}"]}
    errors = list(errors)
    if kind is not None and detected != kind:
        errors.insert(0, f"expected a {kind} document, got {detected}")
    return {"kind": detected, "valid": not errors, "errors": errors}


def check_kind(data: Any, expected: str, label: str) -> None:
    """Raise :class:`DocumentError` unless ``data`` is a valid ``expected`` document."""
    if not isinstance(data, Mapping):
        raise DocumentError(f"{label}: expected a {expected} JSON object")
    try:
        kind, errs = detect_document(data)
    except Exception as exc:
        raise DocumentError(f"{label}: cannot parse {expected} document: {exc}") from exc
    if kind != expected:
        raise DocumentError(f"{label}: expected a {expected} document, got {kind}")
    if errs:
        raise DocumentError(f"{label} ({kind}) is invalid: " + "; ".join(errs), {"errors": errs})


# --------------------------------------------------------------------------- #
# Server-path guards (the API never reads arbitrary server files)             #
# --------------------------------------------------------------------------- #
def reject_server_paths(
    deployment: Mapping[str, Any] | None = None, hardware: Mapping[str, Any] | None = None
) -> None:
    """Reject document fields that would make the engine read a server-side path.

    * ``deployment.fusions.graph_patch_path`` (pass ``graph_patch`` inline instead);
    * ``chip_profiles.*.efficiency_model.calibration_profile`` given as a string
      (a file path for the cost model; inline tables are allowed).
    """
    if deployment is not None:
        fusions = deployment.get("fusions") or {}
        if isinstance(fusions, Mapping) and fusions.get("graph_patch_path") is not None:
            raise DocumentError(
                "deployment.fusions.graph_patch_path is not honoured by the API; "
                "pass the patch inline as 'graph_patch'",
                {"field": "fusions.graph_patch_path"},
            )
    if hardware is not None:
        for chip, profile in (hardware.get("chip_profiles") or {}).items():
            em = (profile or {}).get("efficiency_model") if isinstance(profile, Mapping) else None
            if isinstance(em, Mapping) and isinstance(em.get("calibration_profile"), str):
                raise DocumentError(
                    f"chip_profiles.{chip}.efficiency_model.calibration_profile is a file path, "
                    "which the API does not read; pass the calibration table inline",
                    {"field": f"chip_profiles.{chip}.efficiency_model.calibration_profile"},
                )


# --------------------------------------------------------------------------- #
# Bundled resources (allow-listed catalogue)                                  #
# --------------------------------------------------------------------------- #
#: Schemas exposed by the API (``schemas/<name>.schema.json``).
SCHEMA_NAMES = ("simgraph", "cluster_hardware", "deployment", "workload")
#: Sample kinds exposed by the API (``configs/<kind>/*.json``).
SAMPLE_KINDS = ("graphs", "hardware", "deployments", "workloads")


def default_resource_root() -> Path:
    """Repository root holding ``schemas/`` and ``configs/`` (source checkout layout)."""
    return Path(__file__).resolve().parents[3]


def _sample_name(path: Path) -> str:
    name = path.name
    for suffix in (".simgraph.json", ".json"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name  # pragma: no cover - filtered by glob


@dataclass
class ResourceCatalogue:
    """Allow-list of server-side files the API may serve, built once from ``root``.

    Lookups are plain dictionary hits, so a request can never name a path that
    was not enumerated here (path traversal resolves to "unknown" -> 404).
    """

    root: Path
    schemas: dict[str, Path] = field(default_factory=dict)
    samples: dict[str, dict[str, Path]] = field(default_factory=dict)

    @classmethod
    def scan(cls, root: Path | None = None) -> ResourceCatalogue:
        root = Path(root) if root is not None else default_resource_root()
        cat = cls(root=root)
        for name in SCHEMA_NAMES:
            p = root / "schemas" / f"{name}.schema.json"
            if p.is_file():
                cat.schemas[name] = p
        for kind in SAMPLE_KINDS:
            entries: dict[str, Path] = {}
            d = root / "configs" / kind
            if d.is_dir():
                for p in sorted(d.glob("*.json")):
                    if p.is_file() and not p.is_symlink():
                        entries[_sample_name(p)] = p
            cat.samples[kind] = entries
        return cat

    def schema_path(self, name: str) -> Path | None:
        if name.endswith(".schema.json"):
            name = name[: -len(".schema.json")]
        return self.schemas.get(name)

    def sample_path(self, kind: str, name: str) -> Path | None:
        entries = self.samples.get(kind) or {}
        if name not in entries and name.endswith(".json"):
            name = _sample_name(Path(name))
        return entries.get(name)

    def sample_listing(self) -> dict[str, list[dict[str, str]]]:
        return {
            kind: [{"name": n, "file": p.name} for n, p in entries.items()]
            for kind, entries in self.samples.items()
        }


__all__ = [
    "DOCUMENT_KINDS",
    "SAMPLE_KINDS",
    "SCHEMA_NAMES",
    "DocumentError",
    "ResourceCatalogue",
    "check_kind",
    "default_resource_root",
    "detect_document",
    "reject_server_paths",
    "validate_document",
]
