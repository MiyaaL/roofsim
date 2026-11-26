"""Online vLLM / SGLang ``torch.compile`` backend hook dumping portable .simgraph.json (M2-03).

``make_roofsim_compile_backend(output_dir)`` returns a backend callable
``(gm, example_inputs) -> callable`` suitable for ``torch.compile(backend=...)``
or for wrapping vLLM / SGLang piecewise-compile backends.  Every FX subgraph it
receives is converted through the same :class:`CanonicalOpRegistry` as the
offline capture and written to ``<output_dir>/<framework>_subgraph_<idx>.simgraph.json``;
``manifest.json`` records one entry per subgraph.

Guarantees:

* Capture failures never break the host model: they are caught, recorded in
  the manifest (``status: "error"``) and the backend falls through.
* The compiled callable returned is ``fallback_backend(gm, example_inputs)`` if
  given, else ``gm.forward`` -- no per-call hooks, so zero steady-state overhead.
* Subgraph index allocation and manifest writes are thread-safe.

Importing this module does not import PyTorch.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from roofsim.frontends.op_registry import CanonicalOpRegistry, default_registry

MANIFEST_NAME = "manifest.json"
_SOURCE_FRONTENDS = {"vllm": "vllm_runtime_hook", "sglang": "sglang_runtime_hook"}
_SOURCE_KEY = re.compile(r"\['([^']*)'\]|\[(\d+)\]|\.([A-Za-z_][A-Za-z0-9_]*)")
_WEIGHT_CONTAINERS = ("_parameters", "_buffers")


def _source_name(grapharg: Any) -> str | None:
    source = getattr(grapharg, "source", None)
    if source is None:
        return None
    name = getattr(source, "name", None)
    try:
        text = name() if callable(name) else name
    except Exception:  # noqa: BLE001 - best effort
        return None
    return text if isinstance(text, str) else None


def weight_key_from_source(source_name: str) -> str | None:
    """``L['self']._modules['l']._modules['0']._parameters['weight']`` -> ``l.0.weight``.

    Returns ``None`` if the source is not a parameter/buffer access.
    """
    tokens = [a or b or c for a, b, c in _SOURCE_KEY.findall(source_name)]
    if not any(t in _WEIGHT_CONTAINERS for t in tokens):
        return None
    # tokens[0] is the frame-local name of the root module (``self``, ``m``, ...).
    path = [t for t in tokens[1:] if t not in ("_modules", *_WEIGHT_CONTAINERS)]
    return ".".join(path) if path else source_name


def _weight_placeholders(gm: Any, example_inputs: list[Any]) -> dict[str, str]:
    import torch

    mapping: dict[str, str] = {}
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    for idx, node in enumerate(placeholders):
        example = example_inputs[idx] if idx < len(example_inputs) else None
        src = _source_name(node.meta.get("grapharg"))
        key = weight_key_from_source(src) if src else None
        if key is None and isinstance(example, torch.nn.Parameter):
            key = node.name
        if key is not None:
            mapping[node.name] = key
    return mapping


class RoofSimCaptureBackend:
    """Callable ``torch.compile`` backend that exports each FX subgraph to SimGraph JSON."""

    def __init__(
        self,
        output_dir: str | Path,
        *,
        framework: str = "sglang",
        fallback_backend: Callable[..., Any] | None = None,
        registry: CanonicalOpRegistry | None = None,
        fold_layers: bool = False,
        strict: bool = False,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.framework = framework
        self.fallback_backend = fallback_backend
        self.registry = registry
        self.fold_layers = fold_layers
        self.strict = strict
        self._lock = threading.Lock()
        self._next_index = 0
        self._entries: list[dict[str, Any]] = []

    @property
    def manifest_path(self) -> Path:
        return self.output_dir / MANIFEST_NAME

    @property
    def entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(e) for e in self._entries]

    def _allocate_index(self) -> int:
        with self._lock:
            idx = self._next_index
            self._next_index += 1
            return idx

    def _record(self, entry: dict[str, Any]) -> None:
        with self._lock:
            self._entries.append(entry)
            self._entries.sort(key=lambda e: e["index"])
            doc = {
                "framework": self.framework,
                "source_frontend": _SOURCE_FRONTENDS.get(self.framework, "sglang_runtime_hook"),
                "num_subgraphs": len(self._entries),
                "subgraphs": self._entries,
            }
            self.output_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.manifest_path.with_suffix(f".json.tmp{os.getpid()}.{threading.get_ident()}")
            tmp.write_text(json.dumps(doc, indent=2, sort_keys=False) + "\n", encoding="utf-8")
            os.replace(tmp, self.manifest_path)

    def _capture(self, idx: int, gm: Any, example_inputs: list[Any]) -> dict[str, Any]:
        from roofsim.frontends.fx_capture import graph_module_to_simgraph

        registry = self.registry if self.registry is not None else default_registry()
        name = f"{self.framework}_subgraph_{idx}"
        result = graph_module_to_simgraph(
            gm,
            registry=registry,
            graph_id=name,
            model_name=name,
            source_frontend=_SOURCE_FRONTENDS.get(self.framework, "sglang_runtime_hook"),
            strict=self.strict,
            weight_placeholders=_weight_placeholders(gm, example_inputs),
            fold_layers=self.fold_layers,
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / f"{name}.simgraph.json"
        result.graph.save(path)
        return {
            "file": path.name,
            "num_nodes": len(result.graph.nodes),
            "num_edges": len(result.graph.edges),
            "num_fx_nodes": result.report.num_fx_nodes,
            "op_counts": dict(sorted(result.report.op_counts.items())),
            "unmapped_ops": dict(sorted(result.report.unmapped_ops.items())),
            "symbolic_dims": result.report.symbolic_dims,
            "warnings": result.report.warnings,
        }

    def __call__(self, gm: Any, example_inputs: list[Any]) -> Callable[..., Any]:
        idx = self._allocate_index()
        started = time.perf_counter()
        entry: dict[str, Any] = {"index": idx}
        try:
            entry.update(self._capture(idx, gm, list(example_inputs)))
            entry["status"] = "ok"
        except Exception as exc:  # noqa: BLE001 - never break the host model
            entry.update({"status": "error", "error": f"{type(exc).__name__}: {exc}", "num_nodes": 0})
        entry["capture_ms"] = round((time.perf_counter() - started) * 1e3, 3)
        try:
            self._record(entry)
        except Exception:  # noqa: BLE001 - manifest I/O must not break the host either
            pass
        if self.fallback_backend is not None:
            return self.fallback_backend(gm, example_inputs)
        return gm.forward


def make_roofsim_compile_backend(
    output_dir: str | Path,
    *,
    framework: str = "sglang",
    fallback_backend: Callable[..., Any] | None = None,
    registry: CanonicalOpRegistry | None = None,
    fold_layers: bool = False,
    strict: bool = False,
) -> RoofSimCaptureBackend:
    """Return a ``torch.compile`` backend that exports captured FX graphs to .simgraph.json."""
    return RoofSimCaptureBackend(
        output_dir,
        framework=framework,
        fallback_backend=fallback_backend,
        registry=registry,
        fold_layers=fold_layers,
        strict=strict,
    )


def load_manifest(output_dir: str | Path) -> Mapping[str, Any]:
    return json.loads((Path(output_dir) / MANIFEST_NAME).read_text(encoding="utf-8"))


__all__ = [
    "MANIFEST_NAME",
    "RoofSimCaptureBackend",
    "load_manifest",
    "make_roofsim_compile_backend",
    "weight_key_from_source",
]
