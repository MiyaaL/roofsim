"""Locate configuration data bundled with RoofSim (pure standard library).

Data that is versioned under ``configs/<name>/`` in the repository (fusion
recipes, op-rule packs, ...) ships in a wheel as
``<prefix>/share/roofsim/configs/<name>`` (``[tool.setuptools.data-files]`` in
``pyproject.toml``).  :func:`bundled_config_dir` finds it in either layout.
"""

from __future__ import annotations

import site
import sys
import sysconfig
from collections.abc import Iterable
from pathlib import Path

#: Repository root of this source tree (meaningless for an installed wheel).
SOURCE_ROOT = Path(__file__).resolve().parents[2]


def bundled_config_dir(
    name: str,
    *,
    source_root: str | Path | None = None,
    prefixes: Iterable[str | Path] | None = None,
) -> Path | None:
    """``configs/<name>`` of a source checkout, else of an installed wheel, else ``None``.

    ``source_root`` defaults to the repository root of this source tree;
    ``prefixes`` default to the interpreter's data / install prefixes, under
    which a wheel installs ``share/roofsim/configs/<name>``.
    """
    root = Path(source_root) if source_root is not None else SOURCE_ROOT
    candidates = [root / "configs" / name]
    if prefixes is None:
        prefixes = (sysconfig.get_path("data"), sys.prefix, sys.base_prefix, site.USER_BASE)
    share = Path("share") / "roofsim" / "configs" / name
    for prefix in dict.fromkeys(str(p) for p in prefixes if p):
        candidates.append(Path(prefix) / share)
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None
