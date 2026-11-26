"""FastAPI wiring for the headless RoofSim API (optional ``server`` extra).

Thin transport only: request models wrap the v0.1 JSON documents as plain
``dict[str, Any]`` (the single source of truth stays in ``schemas/`` and the
Python validators) and every endpoint delegates to :mod:`roofsim.api.service`.
Endpoints are sync ``def`` so the CPU-bound simulation runs in the threadpool,
off the event loop.  Import this module only through :func:`roofsim.api.create_app`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, FastAPI, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt
from starlette.exceptions import HTTPException as StarletteHTTPException

from roofsim import __version__
from roofsim.api import API_PREFIX, service
from roofsim.api.documents import (
    DOCUMENT_KINDS,
    DocumentError,
    ResourceCatalogue,
    default_resource_root,
    validate_document,
)
from roofsim.engine.sweep import UnboundSymbolsError, UsageError

log = logging.getLogger("roofsim.api")

Document = dict[str, Any]
CostMode = Literal["roofline_ideal", "calibrated"]
SweepValue = StrictInt | StrictBool | str


# --------------------------------------------------------------------------- #
# Request models (thin wrappers; documents stay dict[str, Any])               #
# --------------------------------------------------------------------------- #
class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ValidateBody(_Body):
    kind: Literal["simgraph", "cluster_hardware", "deployment", "workload"] | None = None
    document: Document


class RoutesBody(_Body):
    hardware: Document
    role_bindings: dict[str, list[str]] = Field(min_length=1)
    fabric_override: str = "auto"
    p2d_pairs: list[tuple[str, str]] | None = None


class LowerBody(_Body):
    graph: Document
    deployment: Document
    role: str | None = None
    bindings: dict[str, StrictInt] | None = None
    graph_patch: Document | None = None
    hardware: Document | None = None


class FusionGroupModel(_Body):
    group_id: str = Field(min_length=1)
    member_node_ids: list[str] = Field(min_length=1)
    fusion_kind: str | None = None
    comm_sm_fraction: float | None = None


class FuseBody(_Body):
    graph: Document
    graph_patch: Document | None = None
    group: FusionGroupModel
    deployment: Document | None = None


class UnfuseBody(_Body):
    graph: Document
    graph_patch: Document | None = None
    group_id: str = Field(min_length=1)
    deployment: Document | None = None


class ApplyBody(_Body):
    graph: Document
    graph_patch: Document | None = None
    deployment: Document | None = None


class ExpandBody(_Body):
    graph: Document


class SimulateBody(_Body):
    graph: Document
    hardware: Document
    deployment: Document
    workload: Document
    scenario: str | None = None
    role: str | None = None
    mode: CostMode | None = None
    bindings: dict[str, StrictInt] | None = None
    graph_patch: Document | None = None


class SweepBody(SimulateBody):
    params: dict[str, list[SweepValue]] = Field(default_factory=dict)
    max_points: int | None = Field(default=None, ge=1)


class ExportBody(SweepBody):
    """A simulate body, or a sweep body when ``params`` is non-empty."""


# --------------------------------------------------------------------------- #
# Error contract                                                              #
# --------------------------------------------------------------------------- #
def _error(status: int, etype: str, message: str, details: Any = None) -> JSONResponse:
    err: dict[str, Any] = {"type": etype, "message": message}
    if details is not None:
        err["details"] = details
    return JSONResponse({"error": jsonable_encoder(err)}, status_code=status)


def _domain_error(exc: Exception) -> JSONResponse:
    if isinstance(exc, service.SweepTooLargeError):
        return _error(422, "sweep_too_large", str(exc),
                      {"n_points": exc.n_points, "max_points": exc.max_points})
    if isinstance(exc, UnboundSymbolsError):
        return _error(400, "unbound_symbols", str(exc), {"symbols": exc.symbols})
    if isinstance(exc, service.DeploymentRequiredError):
        return _error(400, "deployment_required", str(exc), exc.details)
    if isinstance(exc, DocumentError):
        return _error(400, "invalid_document", str(exc), exc.details)
    if isinstance(exc, UsageError):
        return _error(400, "usage_error", str(exc))
    if isinstance(exc, KeyError):
        return _error(400, "domain_error", f"missing key: {exc}")
    return _error(400, "domain_error", str(exc))


class _DomainFailure(Exception):
    def __init__(self, exc: Exception) -> None:
        super().__init__(str(exc))
        self.exc = exc


def _call(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Run a service call, mapping engine domain errors to :class:`_DomainFailure`."""
    try:
        return fn(*args, **kwargs)
    except (ValueError, KeyError, ZeroDivisionError) as exc:
        raise _DomainFailure(exc) from exc


def _install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(_DomainFailure)
    async def _on_domain(_req: Request, exc: _DomainFailure) -> JSONResponse:
        return _domain_error(exc.exc)

    @app.exception_handler(RequestValidationError)
    async def _on_validation(_req: Request, exc: RequestValidationError) -> JSONResponse:
        return _error(422, "request_validation", "Malformed request body", exc.errors())

    @app.exception_handler(StarletteHTTPException)
    async def _on_http(_req: Request, exc: StarletteHTTPException) -> JSONResponse:
        etype = "not_found" if exc.status_code == 404 else "http_error"
        return _error(exc.status_code, etype, str(exc.detail))

    @app.exception_handler(Exception)
    async def _on_crash(_req: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled API error", exc_info=exc)
        return _error(500, "internal_error", "Internal server error")


def _not_found(what: str) -> StarletteHTTPException:
    return StarletteHTTPException(status_code=404, detail=f"{what} not found")


def _json_file(path: Path) -> JSONResponse:
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


# --------------------------------------------------------------------------- #
# Routes                                                                      #
# --------------------------------------------------------------------------- #
def build_router(catalogue: ResourceCatalogue, max_sweep_points: int) -> APIRouter:
    r = APIRouter(prefix=API_PREFIX)

    def cap(requested: int | None) -> int:
        return min(requested or max_sweep_points, max_sweep_points)

    @r.get("/health", tags=["meta"])
    def health() -> dict[str, Any]:
        return service.health()

    @r.get("/meta", tags=["meta"])
    def meta() -> dict[str, Any]:
        return service.meta(max_sweep_points) | {"document_kinds": list(DOCUMENT_KINDS)}

    @r.get("/schemas", tags=["resources"])
    def list_schemas() -> dict[str, Any]:
        return {"schemas": sorted(catalogue.schemas)}

    @r.get("/schemas/{name}", tags=["resources"])
    def get_schema(name: str) -> JSONResponse:
        path = catalogue.schema_path(name)
        if path is None:
            raise _not_found(f"schema {name!r}")
        return _json_file(path)

    @r.get("/samples", tags=["resources"])
    def list_samples() -> dict[str, Any]:
        return {"samples": catalogue.sample_listing()}

    @r.get("/samples/{kind}/{name}", tags=["resources"])
    def get_sample(kind: str, name: str) -> JSONResponse:
        path = catalogue.sample_path(kind, name)
        if path is None:
            raise _not_found(f"sample {kind}/{name}")
        return _json_file(path)

    @r.post("/validate", tags=["documents"])
    def validate(body: ValidateBody) -> dict[str, Any]:
        return validate_document(body.document, body.kind)

    @r.post("/hardware/routes", tags=["hardware"])
    def hardware_routes(body: RoutesBody) -> JSONResponse:
        out = _call(
            service.hardware_routes, body.hardware, body.role_bindings,
            fabric_override=body.fabric_override, p2d_pairs=body.p2d_pairs,
        )
        return JSONResponse(service.json_safe(out))

    @r.post("/graph/lower", tags=["graph"])
    def graph_lower(body: LowerBody) -> JSONResponse:
        out = _call(
            service.lower, body.graph, body.deployment, body.role, bindings=body.bindings,
            graph_patch=body.graph_patch, hardware=body.hardware,
        )
        return JSONResponse(service.json_safe(out))

    @r.post("/graph/patch/fuse", tags=["graph"])
    def graph_fuse(body: FuseBody) -> JSONResponse:
        out = _call(
            service.fuse, body.graph, body.group.model_dump(exclude_none=True), body.graph_patch,
            deployment=body.deployment,
        )
        return JSONResponse(service.json_safe(out))

    @r.post("/graph/patch/unfuse", tags=["graph"])
    def graph_unfuse(body: UnfuseBody) -> JSONResponse:
        out = _call(service.unfuse, body.graph, body.group_id, body.graph_patch,
                    deployment=body.deployment)
        return JSONResponse(service.json_safe(out))

    @r.post("/graph/patch/apply", tags=["graph"])
    def graph_apply(body: ApplyBody) -> JSONResponse:
        out = _call(service.apply, body.graph, body.graph_patch, deployment=body.deployment)
        return JSONResponse(service.json_safe(out))

    @r.post("/graph/expand", tags=["graph"])
    def graph_expand(body: ExpandBody) -> JSONResponse:
        return JSONResponse(service.json_safe(_call(service.expand, body.graph)))

    @r.post("/simulate", tags=["simulation"])
    def simulate(body: SimulateBody) -> JSONResponse:
        return JSONResponse(_call(service.simulate, body.model_dump()))

    @r.post("/sweep", tags=["simulation"])
    def sweep(body: SweepBody) -> JSONResponse:
        return JSONResponse(_call(service.sweep, body.model_dump(), cap(body.max_points)))

    @r.post("/export/{fmt}", tags=["simulation"])
    def export(
        fmt: str,
        body: ExportBody,
        csv_table: Literal["ops", "summary"] = Query("ops"),
    ) -> Response:
        if fmt not in service.EXPORT_MEDIA_TYPES:
            raise _not_found(f"export format {fmt!r}")
        payload, media, filename = _call(
            service.export, fmt, body.model_dump(), max_points=cap(body.max_points),
            csv_table=csv_table,
        )
        return Response(
            content=payload,
            media_type=media,
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    return r


# --------------------------------------------------------------------------- #
# Static GUI bundle                                                           #
# --------------------------------------------------------------------------- #
def _mount_static(app: FastAPI, static_dir: Path | None) -> None:
    if static_dir is None or not (static_dir / "index.html").is_file():

        @app.get("/", include_in_schema=False)
        def root() -> dict[str, Any]:
            return {
                "name": "roofsim",
                "version": __version__,
                "docs": "/api/docs",
                "openapi": f"{API_PREFIX}/openapi.json",
            }

        return

    root_dir = static_dir.resolve()
    index = root_dir / "index.html"

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str) -> FileResponse:
        if full_path == "api" or full_path.startswith("api/"):
            raise _not_found(f"/{full_path}")
        if full_path:
            candidate = (root_dir / full_path).resolve()
            if candidate.is_relative_to(root_dir) and candidate.is_file():
                return FileResponse(candidate)
        return FileResponse(index)


# --------------------------------------------------------------------------- #
# Factory                                                                     #
# --------------------------------------------------------------------------- #
def create_app(
    *,
    static_dir: str | Path | None = None,
    cors_origins: list[str] | tuple[str, ...] | None = None,
    resource_root: str | Path | None = None,
    max_sweep_points: int = service.DEFAULT_MAX_SWEEP_POINTS,
) -> FastAPI:
    """Build the API app.

    * ``static_dir`` — GUI bundle mounted at ``/`` with SPA fallback (default:
      ``<repo>/web/dist`` when it exists); otherwise ``/`` returns a docs pointer.
    * ``cors_origins`` — explicit allow-list (default: no CORS).
    * ``resource_root`` — directory holding ``schemas/`` and ``configs/`` for
      the allow-listed catalogue (default: the source checkout root).
    * ``max_sweep_points`` — cap of the sweep cartesian product (422 above it).
    """
    root = Path(resource_root) if resource_root is not None else default_resource_root()
    catalogue = ResourceCatalogue.scan(root)
    if static_dir is None:
        default_static = default_resource_root() / "web" / "dist"
        static = default_static if default_static.is_dir() else None
    else:
        static = Path(static_dir)

    app = FastAPI(
        title="RoofSim API",
        version=__version__,
        description="Headless RoofSim simulation & graph-edit API (M3-01).",
        openapi_url=f"{API_PREFIX}/openapi.json",
        docs_url="/api/docs",
        redoc_url=None,
    )
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cors_origins),
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
            expose_headers=["Content-Disposition"],
        )
    _install_error_handlers(app)
    app.include_router(build_router(catalogue, max_sweep_points))
    _mount_static(app, static)
    app.state.catalogue = catalogue
    return app


__all__ = [
    "ApplyBody",
    "ExportBody",
    "FuseBody",
    "LowerBody",
    "RoutesBody",
    "SimulateBody",
    "SweepBody",
    "UnfuseBody",
    "ValidateBody",
    "build_router",
    "create_app",
]
