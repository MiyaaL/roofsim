"""Transport-agnostic API operations (pure standard library, no FastAPI / pydantic).

Every function takes plain JSON documents (``dict``) and returns JSON-able
values.  They only orchestrate the existing engine (:mod:`roofsim.engine.sweep`,
:mod:`roofsim.passes`, :mod:`roofsim.hardware`, :mod:`roofsim.exporters`); no
validation, lowering or cost logic is re-implemented here.  The CLI
``simulate`` / ``sweep`` commands build their records through
:func:`simulate_records` / :func:`sweep_records` too, so CLI and API cannot drift.

Errors: :class:`~roofsim.api.documents.DocumentError` (bad / disallowed
documents), :class:`~roofsim.engine.sweep.UsageError` (unknown scenario / role /
unbound symbols / bad sweep params), :class:`SweepTooLargeError` and plain
``ValueError`` / ``KeyError`` from the engine.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from roofsim import __version__
from roofsim.api.documents import DocumentError, check_kind, reject_server_paths
from roofsim.hardware.topology import ClusterTopology
from roofsim.ir.simgraph import SimGraph

DEFAULT_MAX_SWEEP_POINTS = 512

#: API export formats -> ``(media type, download file name)``.
EXPORT_MEDIA_TYPES: dict[str, tuple[str, str]] = {
    "json": ("application/json", "results.json"),
    "csv": ("text/csv; charset=utf-8", "ops.csv"),
    "perfetto": ("application/json", "trace.perfetto.json"),
    "xlsx": ("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "report.xlsx"),
    "html": ("text/html; charset=utf-8", "report.html"),
}
CSV_TABLES = ("ops", "summary")


class DeploymentRequiredError(DocumentError):
    """``graph_patch.unfuse`` names groups that only a fusion preset can create."""

    def __init__(self, group_ids: Sequence[str]) -> None:
        self.group_ids = list(group_ids)
        ids = ", ".join(repr(g) for g in self.group_ids)
        super().__init__(
            f"graph_patch.unfuse references fusion group(s) {ids} that are not supernodes of "
            "the graph; unfuse entries name preset-created groups, so a deployment (fusion "
            "preset in deployment.fusions) must be supplied",
            {"group_ids": self.group_ids},
        )


class SweepTooLargeError(ValueError):
    def __init__(self, n_points: int, max_points: int) -> None:
        self.n_points = n_points
        self.max_points = max_points
        super().__init__(f"sweep has {n_points} points, more than the allowed max_points={max_points}")


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #
def json_safe(value: Any) -> Any:
    """Recursively convert to strict-JSON values (non-finite floats -> ``None``)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def check_bindings(binds: Mapping[str, Any] | None) -> dict[str, int]:
    out: dict[str, int] = {}
    for key, val in (binds or {}).items():
        if not isinstance(key, str) or not key.isidentifier():
            raise DocumentError(f"bad binding {key!r}: symbol names must be identifiers")
        if isinstance(val, bool) or not isinstance(val, int):
            raise DocumentError(f"bad binding {key}={val!r}: value must be an integer")
        out[key] = val
    return out


def load_graph(data: Any, label: str = "graph") -> SimGraph:
    check_kind(data, "simgraph", label)
    return SimGraph.from_dict(copy.deepcopy(dict(data)))


def load_topology(data: Any, label: str = "hardware") -> ClusterTopology:
    check_kind(data, "cluster_hardware", label)
    return ClusterTopology.from_dict(copy.deepcopy(dict(data)))


def check_deployment(data: Any, label: str = "deployment") -> dict[str, Any]:
    check_kind(data, "deployment", label)
    return copy.deepcopy(dict(data))


def check_workload(data: Any, label: str = "workload") -> dict[str, Any]:
    check_kind(data, "workload", label)
    return copy.deepcopy(dict(data))


def check_patch(patch: Any) -> dict[str, Any] | None:
    from roofsim.passes.fusion import validate_graph_patch

    if patch is None:
        return None
    try:
        validate_graph_patch(patch)
    except ValueError as exc:
        raise DocumentError(f"graph_patch is invalid: {exc}") from exc
    return copy.deepcopy(dict(patch))


# --------------------------------------------------------------------------- #
# Records (shared with the CLI)                                               #
# --------------------------------------------------------------------------- #
def simulate_records(
    graph: SimGraph,
    topology: ClusterTopology,
    deployment: Mapping[str, Any],
    workload: Mapping[str, Any],
    *,
    scenario: str | None = None,
    role: str | None = None,
    mode: str | None = None,
    binds: Mapping[str, int] | None = None,
    graph_patch: Mapping[str, Any] | None = None,
) -> list[Any]:
    """One :class:`SimulationRecord` per selected scenario (raises on any error)."""
    from roofsim.engine.sweep import select_scenarios, simulate_scenario

    return [
        simulate_scenario(
            graph, topology, deployment, sc, role=role, mode=mode, binds=binds,
            pricing=workload.get("pricing"), graph_patch=graph_patch,
        )
        for sc in select_scenarios(workload, scenario)
    ]


def sweep_point_count(n_scenarios: int, value_counts: Sequence[int]) -> int:
    return n_scenarios * math.prod(value_counts)


def sweep_records(
    graph: SimGraph,
    topology: ClusterTopology,
    deployment: Mapping[str, Any],
    workload: Mapping[str, Any],
    param_specs: Sequence[str],
    *,
    scenario: str | None = None,
    role: str | None = None,
    mode: str | None = None,
    binds: Mapping[str, int] | None = None,
    graph_patch: Mapping[str, Any] | None = None,
    max_points: int | None = None,
) -> list[Any]:
    """Sweep records (failing points are ``status="error"`` records)."""
    from roofsim.engine.sweep import build_sweep_params, run_sweep, select_scenarios

    params = build_sweep_params(list(param_specs), graph, deployment)
    scenarios = select_scenarios(workload, scenario)
    if max_points is not None:
        n = sweep_point_count(len(scenarios), [len(p.values) for p in params])
        if n > max_points:
            raise SweepTooLargeError(n, max_points)
    return run_sweep(
        graph, topology, deployment, scenarios, params, role=role, mode=mode, binds=binds,
        pricing=workload.get("pricing"), graph_patch=graph_patch,
    )


def records_document(records: Sequence[Any]) -> dict[str, Any]:
    """The CLI ``--format json`` document (``{"format", "records"}``)."""
    from roofsim.exporters.json_export import to_document

    return to_document(records)


def param_specs(params: Mapping[str, Sequence[Any]]) -> list[str]:
    """``{"key": [v1, v2]}`` -> ``["key=v1,v2"]`` (the CLI ``--param`` syntax)."""
    specs: list[str] = []
    for key, values in params.items():
        if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or not values:
            raise DocumentError(f"sweep param {key!r} must be a non-empty list of values")
        raw: list[str] = []
        for v in values:
            if isinstance(v, bool):
                s = "true" if v else "false"
            elif isinstance(v, (int, str)):
                s = str(v)
            else:
                raise DocumentError(f"sweep param {key!r}: value {v!r} must be an integer, bool or string")
            if "," in s or not s.strip():
                raise DocumentError(f"sweep param {key!r}: value {v!r} must be non-empty and comma-free")
            raw.append(s)
        specs.append(f"{key}=" + ",".join(raw))
    return specs


# --------------------------------------------------------------------------- #
# Operations                                                                  #
# --------------------------------------------------------------------------- #
def health() -> dict[str, Any]:
    return {"status": "ok", "version": __version__}


def meta(max_sweep_points: int = DEFAULT_MAX_SWEEP_POINTS) -> dict[str, Any]:
    from roofsim.cost.calibration import COST_MODES
    from roofsim.engine.sweep import SCENARIO_FIELDS
    from roofsim.ir.recipes import list_quant_recipes
    from roofsim.ir.simgraph import OpType
    from roofsim.passes.fusion import FUSION_KINDS, get_fusion_preset, list_fusion_presets
    from roofsim.passes.sharding import DEFAULT_COLLECTIVE_AXIS, PARALLEL_AXES

    return {
        "version": __version__,
        "fusion_presets": [
            {"name": n, "description": get_fusion_preset(n).description} for n in list_fusion_presets()
        ],
        "fusion_kinds": sorted(FUSION_KINDS),
        "op_types": [t.value for t in OpType],
        "collective_kinds": sorted(DEFAULT_COLLECTIVE_AXIS),
        "parallel_axes": list(PARALLEL_AXES),
        "dtypes": list_quant_recipes(),
        "export_formats": list(EXPORT_MEDIA_TYPES),
        "cost_modes": list(COST_MODES),
        "sweep_scenario_fields": list(SCENARIO_FIELDS),
        "max_sweep_points": max_sweep_points,
    }


def hardware_routes(
    hardware: Any,
    role_bindings: Mapping[str, Sequence[str]],
    *,
    fabric_override: str = "auto",
    p2d_pairs: Sequence[Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Rank placements + collective route per role, and P->D routes between roles.

    ``p2d_pairs`` defaults to ``[("prefill", "decode")]`` when both roles exist.
    """
    reject_server_paths(hardware=hardware)
    topo = load_topology(hardware)
    if not role_bindings:
        raise DocumentError("role_bindings must not be empty")
    placements: dict[str, list[Any]] = {}
    roles: dict[str, Any] = {}
    for role, bindings in role_bindings.items():
        if not bindings:
            raise DocumentError(f"role {role!r} has no bindings")
        placed = topo.resolve_rank_bindings(list(bindings))
        placements[role] = placed
        roles[role] = {
            "bindings": list(bindings),
            "n_ranks": len(placed),
            "placements": [dataclasses.asdict(p) for p in placed],
            "collective_route": dataclasses.asdict(topo.route_collective(placed, fabric_override)),
            "hourly_cost_cny": topo.role_hourly_cost_cny(placed),
        }
    if p2d_pairs is None:
        p2d_pairs = [("prefill", "decode")] if {"prefill", "decode"} <= set(placements) else []
    p2d: list[dict[str, Any]] = []
    for pair in p2d_pairs:
        if len(pair) != 2:
            raise DocumentError(f"p2d pair {list(pair)!r} must be [src_role, dst_role]")
        src, dst = pair
        missing = [r for r in (src, dst) if r not in placements]
        if missing:
            raise DocumentError(f"p2d pair references unknown roles: {', '.join(missing)}")
        route = topo.route_p2d(placements[src], placements[dst], fabric_override)
        p2d.append({"src_role": src, "dst_role": dst, "route": dataclasses.asdict(route)})
    return {"cluster_id": topo.cluster_id, "roles": roles, "p2d_routes": p2d}


def lower(
    graph: Any,
    deployment: Any,
    role: str | None,
    *,
    bindings: Mapping[str, Any] | None = None,
    graph_patch: Any = None,
    hardware: Any = None,
) -> dict[str, Any]:
    from roofsim.passes.pipeline import lower_graph

    g = load_graph(graph)
    dep = check_deployment(deployment)
    reject_server_paths(deployment=dep, hardware=hardware)
    topo = load_topology(hardware) if hardware is not None else None
    low = lower_graph(
        g, dep, role, bindings=check_bindings(bindings) or None, topology=topo,
        graph_patch=check_patch(graph_patch),
    )
    return {"graph": low.to_dict()}


def expand(graph: Any) -> dict[str, Any]:
    return {"graph": load_graph(graph).expand_layer_groups().to_dict()}


# --------------------------------------------------------------------------- #
# graph_patch editing                                                         #
# --------------------------------------------------------------------------- #
def empty_patch() -> dict[str, Any]:
    from roofsim.passes.fusion import GRAPH_PATCH_SCHEMA_VERSION

    return {"schema_version": GRAPH_PATCH_SCHEMA_VERSION, "fusion_groups": [], "unfuse": []}


def _normalise_patch(patch: Mapping[str, Any] | None) -> dict[str, Any]:
    out = empty_patch()
    if patch:
        out["schema_version"] = patch.get("schema_version", out["schema_version"])
        out["fusion_groups"] = [dict(g) for g in patch.get("fusion_groups") or []]
        out["unfuse"] = list(patch.get("unfuse") or [])
    return out


def _strip_patch_groups(graph: SimGraph, group_ids: set[str] | None) -> SimGraph:
    """Undo patch-created supernodes ``group_ids`` (all when ``None``) so ``graph`` may be patched."""
    from roofsim.ir.simgraph import OpType
    from roofsim.passes.fusion import unfuse_group

    while True:
        live = [
            n for n in graph.nodes
            if n.op_type is OpType.FUSED_SUPERNODE
            and (group_ids is None or n.node_id in group_ids)
            and n.attributes.get("fusion_source") == "graph_patch"
        ]
        if not live:
            return graph
        last = max(live, key=lambda n: int(n.attributes.get("fusion_ordinal", 0) or 0))
        graph = unfuse_group(graph, last.node_id)


def apply_patch(
    graph: SimGraph, patch: Mapping[str, Any], fusions: Mapping[str, Any] | None = None
) -> SimGraph:
    """Run only :class:`~roofsim.passes.fusion.FusionPass` (preset from ``fusions``)."""
    from roofsim.passes.fusion import FusionPass

    fusions = dict(fusions or {})
    fusions.setdefault("preset", "none")
    fusions.pop("graph_patch_path", None)
    return FusionPass().run(graph, {"deployment": {"fusions": fusions}, "graph_patch": dict(patch)})


def _fusions_of(deployment: Any) -> dict[str, Any]:
    if deployment is None:
        return {}
    dep = check_deployment(deployment)
    reject_server_paths(deployment=dep)
    return dict(dep.get("fusions") or {})


def _patched(
    graph: Any,
    old_patch: Mapping[str, Any] | None,
    new_patch: dict[str, Any],
    deployment: Any,
    *,
    strip_all: bool = False,
) -> dict[str, Any]:
    from roofsim.ir.simgraph import OpType

    g = load_graph(graph)
    ids: set[str] | None = None
    if not strip_all:
        ids = {str(x.get("group_id")) for x in (old_patch or {}).get("fusion_groups") or []}
        ids |= {str(x.get("group_id")) for x in new_patch["fusion_groups"]}
    g = _strip_patch_groups(g, ids)
    if deployment is None and new_patch["unfuse"]:
        # Without a preset only supernodes already present in ``graph`` can be unfused.
        live = {n.node_id for n in g.nodes if n.op_type is OpType.FUSED_SUPERNODE}
        missing = [u for u in dict.fromkeys(new_patch["unfuse"]) if u not in live]
        if missing:
            raise DeploymentRequiredError(missing)
    out = apply_patch(g, new_patch, _fusions_of(deployment))
    return {"graph_patch": new_patch, "graph": out.to_dict()}


def fuse(
    graph: Any, group: Mapping[str, Any], graph_patch: Any = None, *, deployment: Any = None
) -> dict[str, Any]:
    """Append ``group`` to ``graph_patch.fusion_groups`` and apply the patch to ``graph``."""
    old = check_patch(graph_patch)
    patch = _normalise_patch(old)
    item = {k: v for k, v in dict(group).items() if v is not None}
    gid = item.get("group_id")
    if any(g.get("group_id") == gid for g in patch["fusion_groups"]):
        raise DocumentError(f"fusion group {gid!r} already exists in graph_patch")
    patch["unfuse"] = [u for u in patch["unfuse"] if u != gid]
    patch["fusion_groups"].append(item)
    check_patch(patch)
    return _patched(graph, old, patch, deployment)


def unfuse(graph: Any, group_id: str, graph_patch: Any = None, *, deployment: Any = None) -> dict[str, Any]:
    """Drop ``group_id`` from the patch groups, or add it to ``unfuse`` (preset groups)."""
    old = check_patch(graph_patch)
    patch = _normalise_patch(old)
    kept = [g for g in patch["fusion_groups"] if g.get("group_id") != group_id]
    if len(kept) != len(patch["fusion_groups"]):
        patch["fusion_groups"] = kept
    elif group_id not in patch["unfuse"]:
        patch["unfuse"].append(group_id)
    return _patched(graph, old, patch, deployment)


def apply(graph: Any, graph_patch: Any = None, *, deployment: Any = None) -> dict[str, Any]:
    """Apply ``graph_patch`` (and the deployment preset) to ``graph``; same path as fuse/unfuse.

    ``graph`` may be the source graph or one returned by fuse/unfuse/apply: every
    ``graph_patch``-created supernode is undone first, so the result only depends on
    the source graph. An empty / ``None`` patch applies only the preset (``none``
    without a deployment).
    """
    patch = _normalise_patch(check_patch(graph_patch))
    check_patch(patch)
    return {"graph": _patched(graph, None, patch, deployment, strip_all=True)["graph"]}


# --------------------------------------------------------------------------- #
# Simulation                                                                  #
# --------------------------------------------------------------------------- #
def _sim_inputs(body: Mapping[str, Any]) -> dict[str, Any]:
    g = load_graph(body.get("graph"))
    topo_doc = body.get("hardware")
    dep = check_deployment(body.get("deployment"))
    reject_server_paths(deployment=dep, hardware=topo_doc if isinstance(topo_doc, Mapping) else None)
    topo = load_topology(topo_doc)
    wl = check_workload(body.get("workload"))
    return {
        "graph": g,
        "topology": topo,
        "deployment": dep,
        "workload": wl,
        "scenario": body.get("scenario"),
        "role": body.get("role"),
        "mode": body.get("mode"),
        "binds": check_bindings(body.get("bindings")),
        "graph_patch": check_patch(body.get("graph_patch")),
    }


def run_simulation(body: Mapping[str, Any]) -> list[Any]:
    i = _sim_inputs(body)
    return simulate_records(
        i["graph"], i["topology"], i["deployment"], i["workload"], scenario=i["scenario"],
        role=i["role"], mode=i["mode"], binds=i["binds"], graph_patch=i["graph_patch"],
    )


def run_sweep_body(body: Mapping[str, Any], max_points: int = DEFAULT_MAX_SWEEP_POINTS) -> list[Any]:
    i = _sim_inputs(body)
    specs = param_specs(body.get("params") or {})
    return sweep_records(
        i["graph"], i["topology"], i["deployment"], i["workload"], specs, scenario=i["scenario"],
        role=i["role"], mode=i["mode"], binds=i["binds"], graph_patch=i["graph_patch"],
        max_points=max_points,
    )


def results_document(records: Sequence[Any]) -> dict[str, Any]:
    """CLI ``--format json`` document plus the exporters' ``summary`` / ``ops`` rows.

    ``records`` is byte-for-byte the CLI ``results.json`` ``records`` list (strict
    JSON: non-finite floats become ``null``); ``summary`` / ``ops`` come from
    :func:`roofsim.exporters.result_to_rows` / :func:`~roofsim.exporters.op_rows`
    (the same builders as the CSV / XLSX exporters).
    """
    from roofsim.exporters import op_rows, result_to_rows

    doc = records_document(records)
    doc["summary"] = result_to_rows(records)
    doc["ops"] = op_rows(records)
    return json_safe(doc)


def simulate(body: Mapping[str, Any]) -> dict[str, Any]:
    return results_document(run_simulation(body))


def sweep(body: Mapping[str, Any], max_points: int = DEFAULT_MAX_SWEEP_POINTS) -> dict[str, Any]:
    from roofsim.engine.sweep import STATUS_OK

    records = run_sweep_body(body, max_points)
    doc = results_document(records)
    n_ok = sum(r.status == STATUS_OK for r in records)
    doc.update(n_points=len(records), n_ok=n_ok, n_error=len(records) - n_ok)
    return doc


def export(
    fmt: str,
    body: Mapping[str, Any],
    *,
    max_points: int = DEFAULT_MAX_SWEEP_POINTS,
    csv_table: str = "ops",
) -> tuple[bytes, str, str]:
    """Render ``fmt`` for a simulate (or sweep, when ``params`` is set) body.

    Returns ``(payload, media_type, filename)``.  Files are produced by the
    registered exporters in a private temp dir that is removed before returning.
    """
    from roofsim.exporters import EXPORTERS
    from roofsim.exporters.csv_export import SUMMARY_FILENAME

    if fmt not in EXPORT_MEDIA_TYPES:
        raise KeyError(fmt)
    if csv_table not in CSV_TABLES:
        raise DocumentError(f"csv_table must be one of {', '.join(CSV_TABLES)}")
    records = run_sweep_body(body, max_points) if body.get("params") else run_simulation(body)
    media, filename = EXPORT_MEDIA_TYPES[fmt]
    fn, default_name = EXPORTERS[fmt]
    with tempfile.TemporaryDirectory(prefix="roofsim-export-") as tmp:
        path = Path(fn(records, Path(tmp) / default_name))
        if fmt == "csv" and csv_table == "summary":
            path = path.with_name(SUMMARY_FILENAME)
            filename = SUMMARY_FILENAME
        payload = path.read_bytes()
    return payload, media, filename


__all__ = [
    "CSV_TABLES",
    "DEFAULT_MAX_SWEEP_POINTS",
    "EXPORT_MEDIA_TYPES",
    "DeploymentRequiredError",
    "SweepTooLargeError",
    "apply",
    "apply_patch",
    "check_bindings",
    "empty_patch",
    "expand",
    "export",
    "fuse",
    "hardware_routes",
    "health",
    "json_safe",
    "lower",
    "meta",
    "param_specs",
    "records_document",
    "results_document",
    "run_simulation",
    "run_sweep_body",
    "simulate",
    "simulate_records",
    "sweep",
    "sweep_point_count",
    "sweep_records",
    "unfuse",
]
