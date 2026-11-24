"""Online vLLM / SGLang torch.compile backend hook dumping portable .simgraph.json (Milestone M2-03)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any


def make_roofsim_compile_backend(
    output_dir: str | Path,
    *,
    framework: str = "sglang",
    fallback_backend: Callable[..., Any] | None = None,
) -> Callable[..., Any]:
    """Return a torch.compile backend callback that exports captured FX graphs to .simgraph.json.

    Implemented in Milestone M2-03.
    """
    raise NotImplementedError("Online vLLM/SGLang torch.compile runtime hook is scheduled for Milestone M2-03.")
