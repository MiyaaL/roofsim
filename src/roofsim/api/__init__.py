"""Headless HTTP API backing the RoofSim Studio GUI (Milestone M3-01).

``import roofsim.api`` is pure standard library.  FastAPI / pydantic / uvicorn
are the optional ``server`` extra (``pip install roofsim[server]``) and are only
imported by :func:`create_app` (which raises a hinted :class:`ImportError`
without them).  The transport-agnostic operations live in
:mod:`roofsim.api.service`; the FastAPI wiring in :mod:`roofsim.api.app`.
"""

from __future__ import annotations

import importlib.util
from typing import Any

SERVER_EXTRA_HINT = "pip install roofsim[server]"
API_PREFIX = "/api/v1"
DEV_CORS_ORIGINS = ("http://localhost:5173",)


def server_available(require_uvicorn: bool = False) -> bool:
    """``True`` when the ``server`` extra is importable (without importing it)."""
    mods = ["fastapi", "pydantic"] + (["uvicorn"] if require_uvicorn else [])
    for mod in mods:
        try:
            if importlib.util.find_spec(mod) is None:
                return False
        except (ImportError, ValueError):  # blocked (sys.modules[mod] = None) or broken
            return False
    return True


def create_app(*, static_dir: Any = None, cors_origins: Any = None, **kwargs: Any) -> Any:
    """Build the FastAPI application (see :func:`roofsim.api.app.create_app`)."""
    try:
        import fastapi  # noqa: F401
        import pydantic  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            f"roofsim.api.create_app() requires FastAPI and pydantic: {SERVER_EXTRA_HINT}"
        ) from exc
    from roofsim.api.app import create_app as _create_app

    return _create_app(static_dir=static_dir, cors_origins=cors_origins, **kwargs)


__all__ = ["API_PREFIX", "DEV_CORS_ORIGINS", "SERVER_EXTRA_HINT", "create_app", "server_available"]
