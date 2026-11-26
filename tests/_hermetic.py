"""Hermetic-environment helpers for agent/GitHub tooling tests.

Tests must never depend on (or read/print/modify) the developer's gitignored
``configs/agents/agents.local.json`` nor on live tokens in the environment.
``ROOFSIM_AGENTS_LOCAL_CONFIG`` redirects ``scripts/agent_runner.py`` and
``scripts/gh_ops.py`` to an explicit local-config path; pointing it at a
non-existent file means "pinned team defaults only".
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest import mock

LOCAL_CONFIG_ENV = "ROOFSIM_AGENTS_LOCAL_CONFIG"

#: Env vars that could leak live credentials / repo routing into tests.
SCRUBBED_ENV_VARS = (
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_MODEL",
    "ANTHROPIC_SMALL_FAST_MODEL",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "ROOFSIM_GH_REPO",
)

_STATE: dict[str, object] = {}


def missing_local_config_path() -> Path:
    """A path guaranteed not to exist (inside a fresh temp dir)."""
    return Path(tempfile.mkdtemp(prefix="roofsim-hermetic-")) / "agents.local.json"


def hermetic_env(local_config: Path | str | None = None, **extra: str) -> dict[str, str]:
    """Copy of ``os.environ`` with tokens scrubbed and the local config redirected."""
    env = {k: v for k, v in os.environ.items() if k not in SCRUBBED_ENV_VARS}
    env[LOCAL_CONFIG_ENV] = str(local_config if local_config is not None else missing_local_config_path())
    env.update(extra)
    return env


def start() -> None:
    """Patch ``os.environ`` for the duration of a test module (call from setUpModule)."""
    patcher = mock.patch.dict(os.environ, hermetic_env(), clear=True)
    patcher.start()
    _STATE["patcher"] = patcher


def stop() -> None:
    """Undo :func:`start` (call from tearDownModule)."""
    patcher = _STATE.pop("patcher", None)
    if patcher is not None:
        patcher.stop()  # type: ignore[attr-defined]
