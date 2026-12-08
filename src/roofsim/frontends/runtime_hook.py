"""Online vLLM / SGLang ``torch.compile`` backend hook dumping portable .simgraph.json (M2-03, M4-01c).

``make_roofsim_compile_backend(output_dir)`` returns a backend callable
``(gm, example_inputs) -> callable`` suitable for ``torch.compile(backend=...)``
or for wrapping vLLM / SGLang piecewise-compile backends.  Every FX subgraph it
receives is converted through the same :class:`CanonicalOpRegistry` as the
offline capture and written to ``<output_dir>/<framework>_subgraph_<idx>.simgraph.json``;
``manifest.json`` records one entry per subgraph.

Graph breaks split a production forward into many small fragments (e.g. at
every attention kernel Dynamo cannot trace).  With ``trace_calls=True`` (the
default) the backend also writes, per fragment, how its placeholders and
outputs relate to its nodes (``<id>.fragment.json``) and records, for the
first ``max_traced_calls`` executions, the runtime identity of every tensor
passed in and out (``calls.jsonl``).  :func:`stitch_capture` -- pure Python,
run after the host process exits -- stitches the fragments of each forward
into one model graph (see :mod:`roofsim.frontends.fragment_stitch`), folds
repeated layers and writes ``model.simgraph.json`` + ``stitch_report.json``.

Guarantees:

* Capture failures never break the host model: they are caught, recorded in
  the manifest (``status: "error"``) and the backend falls through.
* The compiled callable returned is ``fallback_backend(gm, example_inputs)`` if
  given, else ``gm.forward``.  With call tracing it is wrapped by a recorder
  that stops recording (one flag check per call) after ``max_traced_calls``;
  replayed CUDA graphs never run it.
* Subgraph index allocation, manifest and call-log writes are thread-safe.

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

from roofsim.frontends.fragment_stitch import (
    FragmentCall,
    FragmentSpec,
    OutputSpec,
    PlaceholderSpec,
    build_model_graph,
    is_stack_source,
    split_forwards,
)
from roofsim.frontends.op_registry import CanonicalOpRegistry, default_registry
from roofsim.ir.simgraph import SimGraph

MANIFEST_NAME = "manifest.json"
CALLS_NAME = "calls.jsonl"
MODEL_GRAPH_NAME = "model.simgraph.json"
MODEL_UNFOLDED_NAME = "model_unfolded.simgraph.json"
STITCH_REPORT_NAME = "stitch_report.json"
FRAGMENT_SUFFIX = ".fragment.json"
_LOCAL_SOURCE = re.compile(r"^L\['[^']+'\]$")
_SOURCE_KEY = re.compile(r"\['([^']*)'\]|\[(\d+)\]|\.([A-Za-z_][A-Za-z0-9_]*)")
_WEIGHT_CONTAINERS = ("_parameters", "_buffers")


def _source_frontend(framework: str) -> str:
    """``source_frontend`` value for a hook attached to ``framework``: ``<framework>_runtime_hook``."""
    return f"{framework}_runtime_hook"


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


def _weight_placeholders(gm: Any, example_inputs: list[Any]) -> tuple[dict[str, str], set[str]]:
    """``(placeholder -> weight key, placeholders that are buffers)``.

    Buffers (``_buffers[...]`` sources) are derived lookup tables such as rotary
    caches; the converter treats them as constants attached to no node.
    """
    import torch

    mapping: dict[str, str] = {}
    buffers: set[str] = set()
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    for idx, node in enumerate(placeholders):
        example = example_inputs[idx] if idx < len(example_inputs) else None
        src = _source_name(node.meta.get("grapharg"))
        key = weight_key_from_source(src) if src else None
        if key is None and isinstance(example, torch.nn.Parameter):
            key = node.name
        if key is not None:
            mapping[node.name] = key
            if src and "_buffers" in src and not isinstance(example, torch.nn.Parameter):
                buffers.add(node.name)
    return mapping, buffers


def _fragment_spec(
    fragment_id: str, gm: Any, example_inputs: list[Any], result: Any, weights: Mapping[str, str],
    tables: set[str],
) -> FragmentSpec:
    """How a converted fragment's placeholders / outputs relate to its SimNodes."""
    import torch
    from torch.fx import Node

    placeholders: list[PlaceholderSpec] = []
    index: dict[str, int] = {}
    for idx, node in enumerate(n for n in gm.graph.nodes if n.op == "placeholder"):
        example = example_inputs[idx] if idx < len(example_inputs) else None
        src = _source_name(node.meta.get("grapharg"))
        if node.name in tables:
            kind = "table"
        elif node.name in weights:
            kind = "weight"
        elif isinstance(example, torch.Tensor):
            kind = "activation"
        else:
            kind = "other"
        index[node.name] = idx
        placeholders.append(PlaceholderSpec(
            name=node.name,
            kind=kind,
            weight_key=weights.get(node.name),
            stack=is_stack_source(src),
            local=src is None or bool(_LOCAL_SOURCE.match(src)),
        ))
    outputs: list[OutputSpec] = []
    out_node = next((n for n in gm.graph.nodes if n.op == "output"), None)
    values = out_node.args[0] if out_node is not None and out_node.args else ()
    values = values if isinstance(values, (list, tuple)) else (values,)
    for value in values:
        if not isinstance(value, Node):
            outputs.append(OutputSpec())
            continue
        origins = result.origins.get(value.name, [])
        outputs.append(OutputSpec(
            nodes=tuple(sorted(k for kind, k in origins if kind == "node")),
            passthrough=tuple(sorted(index[k] for kind, k in origins if kind == "input" and k in index)),
        ))
    node_inputs = {
        nid: sorted((index[name], tensor) for name, tensor in pairs if name in index)
        for nid, pairs in result.node_inputs.items()
    }
    cid = _compile_id()
    return FragmentSpec(
        fragment_id=fragment_id,
        graph=result.graph,
        placeholders=placeholders,
        outputs=outputs,
        node_inputs={k: v for k, v in node_inputs.items() if v},
        frame_id=cid[0] if cid else None,
        num_fx_nodes=result.report.num_fx_nodes,
    )


def _compile_id() -> list[int | None] | None:
    """``[frame_id, frame_compile_id]`` of the Dynamo compile in progress, if any."""
    try:
        from torch._guards import CompileContext

        cid = CompileContext.current_compile_id()
    except Exception:  # noqa: BLE001 - outside Dynamo (direct backend calls)
        return None
    if cid is None:
        return None
    return [getattr(cid, "frame_id", None), getattr(cid, "frame_compile_id", None)]


def _tensor_ref(torch: Any, value: Any) -> list[Any] | None:
    """Compact runtime identity of a tensor (see :class:`~roofsim.frontends.fragment_stitch.TensorRef`)."""
    if not isinstance(value, torch.Tensor):
        return None
    try:
        from roofsim.frontends.fx_capture import torch_dtype_to_ir

        ptr = value.data_ptr()
        storage = value.untyped_storage()
        dtype, nbytes = torch_dtype_to_ir(value.dtype)
        shape = [int(d) for d in value.shape]
        key = f"{ptr}:{shape}:{list(value.stride())}:{dtype}"
        return [key, shape, dtype, nbytes, f"{storage.data_ptr()}+{storage.nbytes()}"]
    except Exception:  # noqa: BLE001 - tensor subclasses, symbolic sizes, ...
        return None


class _DirState:
    """Per-output-directory state shared by every backend instance of this process.

    Runtimes call ``torch.compile`` once per static batch size, so a hook
    injected into ``torch.compile`` creates several backends writing to one
    directory; they must share index allocation, the manifest and the call
    log or they would overwrite each other's files.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.next_index = 0
        self.entries: list[dict[str, Any]] = []
        self.traced = 0
        self.calls_file: Any = None


_DIR_STATES: dict[str, _DirState] = {}
_DIR_STATES_LOCK = threading.Lock()


def _dir_state(output_dir: Path) -> _DirState:
    key = os.path.abspath(output_dir)
    with _DIR_STATES_LOCK:
        state = _DIR_STATES.get(key)
        if state is None:
            state = _DIR_STATES[key] = _DirState()
        return state


class RoofSimCaptureBackend:
    """Callable ``torch.compile`` backend that exports each FX subgraph to SimGraph JSON.

    Backends of one process writing to the same ``output_dir`` share subgraph
    numbering, the manifest and the call log.

    ``framework`` is a free string naming the runtime the hook is attached to
    (e.g. ``"vllm"``); it is recorded in the manifest, prefixes the subgraph
    file names and yields ``source_frontend = "<framework>_runtime_hook"``.
    There is no framework default: omitted, it is ``"generic"``.  It does not
    select op rules -- pass ``registry=`` for that (default: every bundled pack).
    """

    def __init__(
        self,
        output_dir: str | Path,
        *,
        framework: str = "generic",
        fallback_backend: Callable[..., Any] | None = None,
        registry: CanonicalOpRegistry | None = None,
        fold_layers: bool = False,
        strict: bool = False,
        trace_calls: bool = True,
        max_traced_calls: int = 20000,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.framework = framework
        self.fallback_backend = fallback_backend
        self.registry = registry
        self.fold_layers = fold_layers
        self.strict = strict
        self.trace_calls = trace_calls
        self.max_traced_calls = max_traced_calls
        self._state = _dir_state(self.output_dir)
        self._lock = self._state.lock

    @property
    def manifest_path(self) -> Path:
        return self.output_dir / MANIFEST_NAME

    @property
    def entries(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(e) for e in self._state.entries]

    def _allocate_index(self) -> int:
        with self._lock:
            idx = self._state.next_index
            self._state.next_index += 1
            return idx

    def _record(self, entry: dict[str, Any]) -> None:
        with self._lock:
            entries = self._state.entries
            entries.append(entry)
            entries.sort(key=lambda e: e["index"])
            doc = {
                "framework": self.framework,
                "source_frontend": _source_frontend(self.framework),
                "num_subgraphs": len(entries),
                "subgraphs": entries,
            }
            self.output_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.manifest_path.with_suffix(f".json.tmp{os.getpid()}.{threading.get_ident()}")
            tmp.write_text(json.dumps(doc, indent=2, sort_keys=False) + "\n", encoding="utf-8")
            os.replace(tmp, self.manifest_path)

    def _capture(self, idx: int, gm: Any, example_inputs: list[Any]) -> dict[str, Any]:
        from roofsim.frontends.fx_capture import graph_module_to_simgraph

        registry = self.registry if self.registry is not None else default_registry()
        name = f"{self.framework}_subgraph_{idx}"
        weights, tables = _weight_placeholders(gm, example_inputs)
        result = graph_module_to_simgraph(
            gm,
            registry=registry,
            graph_id=name,
            model_name=name,
            source_frontend=_source_frontend(self.framework),
            strict=self.strict,
            weight_placeholders=weights,
            constant_placeholders=tables,
            fold_layers=self.fold_layers,
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / f"{name}.simgraph.json"
        result.graph.save(path)
        entry: dict[str, Any] = {
            "file": path.name,
            "num_nodes": len(result.graph.nodes),
            "num_edges": len(result.graph.edges),
            "num_fx_nodes": result.report.num_fx_nodes,
            "op_counts": dict(sorted(result.report.op_counts.items())),
            "unmapped_ops": dict(sorted(result.report.unmapped_ops.items())),
            "symbolic_dims": result.report.symbolic_dims,
            "warnings": result.report.warnings,
        }
        if self.trace_calls:
            spec = _fragment_spec(name, gm, example_inputs, result, weights, tables)
            frag = self.output_dir / f"{name}{FRAGMENT_SUFFIX}"
            frag.write_text(json.dumps(spec.to_dict(), indent=1) + "\n", encoding="utf-8")
            entry["fragment"] = frag.name
            entry["frame_id"] = spec.frame_id
            entry["example_shapes"] = [
                list(getattr(x, "shape", ())) if hasattr(x, "shape") else None for x in example_inputs
            ]
            entry["compile_id"] = _compile_id()
        return entry

    # ------------------------------------------------------------ call trace
    def _log_call(self, name: str, args: tuple[Any, ...], out: Any) -> None:
        import torch

        outs = out if isinstance(out, (list, tuple)) else (out,)
        record = {
            "f": name,
            "in": [_tensor_ref(torch, a) for a in args],
            "out": [_tensor_ref(torch, o) for o in outs],
        }
        line = json.dumps(record, separators=(",", ":")) + "\n"
        state = self._state
        with self._lock:
            if state.traced >= self.max_traced_calls:
                return
            state.traced += 1
            if state.calls_file is None:
                self.output_dir.mkdir(parents=True, exist_ok=True)
                state.calls_file = open(self.output_dir / CALLS_NAME, "a", encoding="utf-8")  # noqa: SIM115
            state.calls_file.write(line)
            state.calls_file.flush()

    def _recorder(self, name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        def run(*args: Any) -> Any:
            out = fn(*args)
            if self._state.traced < self.max_traced_calls:
                try:
                    self._log_call(name, args, out)
                except Exception:  # noqa: BLE001 - tracing must never break the host model
                    pass
            return out

        return run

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
            compiled = self.fallback_backend(gm, example_inputs)
        else:
            compiled = gm.forward
        if self.trace_calls and entry.get("status") == "ok" and "fragment" in entry:
            return self._recorder(f"{self.framework}_subgraph_{idx}", compiled)
        return compiled


def make_roofsim_compile_backend(
    output_dir: str | Path,
    *,
    framework: str = "generic",
    fallback_backend: Callable[..., Any] | None = None,
    registry: CanonicalOpRegistry | None = None,
    fold_layers: bool = False,
    strict: bool = False,
    trace_calls: bool = True,
    max_traced_calls: int = 20000,
) -> RoofSimCaptureBackend:
    """Return a ``torch.compile`` backend that exports captured FX graphs to .simgraph.json."""
    return RoofSimCaptureBackend(
        output_dir,
        framework=framework,
        fallback_backend=fallback_backend,
        registry=registry,
        fold_layers=fold_layers,
        strict=strict,
        trace_calls=trace_calls,
        max_traced_calls=max_traced_calls,
    )


# --------------------------------------------------------------------------- #
# Observing uncompiled forwards                                               #
# --------------------------------------------------------------------------- #
OBSERVED_ATTR = "_roofsim_observed_forward"


def compiled_module(target: Any) -> Any:
    """The ``torch.nn.Module`` whose forward a ``torch.compile`` target runs, or ``None``.

    ``target`` may be the module itself, its bound ``forward`` or any chain of
    ``functools.wraps`` wrappers around it (``__wrapped__``), e.g. a
    ``torch.no_grad()``-decorated bound method.
    """
    import torch

    seen: set[int] = set()
    obj = target
    while obj is not None and id(obj) not in seen:
        seen.add(id(obj))
        if isinstance(obj, torch.nn.Module):
            return obj
        owner = getattr(obj, "__self__", None)
        if isinstance(owner, torch.nn.Module) and getattr(obj, "__name__", None) == "forward":
            return owner
        obj = getattr(obj, "__wrapped__", None)
    return None


class EagerForwardObserver:
    """Route a bounded number of a module's *uncompiled* forward calls through a capture compile.

    A runtime may compile its model forward for one phase only (e.g. decode,
    replayed as CUDA graphs) and run the other phase eagerly.  The observer
    replaces the module instance's ``forward`` with a wrapper.  Each call made

    * outside Dynamo tracing (the runtime's own compile still inlines the
      original forward),
    * outside CUDA-graph capture,
    * after the observer is armed (``arm_file`` exists, or no ``arm_file``),
    * while fewer than ``max_calls`` calls were observed,

    runs ``compile_fn(original_forward, backend=backend, dynamic=False)``: one
    static-shape capture per distinct input shape, exported by ``backend``
    like any other compile.  Every other call runs the original forward
    unchanged.  Arming after warm-up keeps synthetic warm-up batches out.
    ``status_file``, if given, is rewritten after every observed call with
    ``{"observed", "max_calls", "errors"}``.
    """

    def __init__(self, module: Any, backend: Callable[..., Any], *, compile_fn: Callable[..., Any],
                 max_calls: int = 16, arm_file: str | Path | None = None,
                 status_file: str | Path | None = None) -> None:
        self.module = module
        self.original = module.forward
        self.backend = backend
        self.compile_fn = compile_fn
        self.max_calls = max_calls
        self.arm_file = Path(arm_file) if arm_file is not None else None
        self.status_file = Path(status_file) if status_file is not None else None
        self.observed = 0
        self.errors: list[str] = []
        self._compiled: Callable[..., Any] | None = None
        self._lock = threading.Lock()

    def _armed(self) -> bool:
        return self.arm_file is None or self.arm_file.exists()

    def _take(self) -> bool:
        import torch

        if self.observed >= self.max_calls or torch.compiler.is_compiling():
            return False
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return False
        if not self._armed():
            return False
        with self._lock:
            if self.observed >= self.max_calls:
                return False
            self.observed += 1
            return True

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        import torch

        if torch.compiler.is_compiling():
            return self.original(*args, **kwargs)
        if not self._take():
            return self.original(*args, **kwargs)
        try:
            if self._compiled is None:
                self._compiled = self.compile_fn(self.original, backend=self.backend, dynamic=False)
            return self._compiled(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - observation must never break the host model
            self.errors.append(f"{type(exc).__name__}: {exc}")
            self.observed = self.max_calls
            return self.original(*args, **kwargs)
        finally:
            self._write_status()

    def status(self) -> dict[str, Any]:
        return {"observed": self.observed, "max_calls": self.max_calls, "errors": list(self.errors)}

    def _write_status(self) -> None:
        if self.status_file is None:
            return
        try:
            self.status_file.parent.mkdir(parents=True, exist_ok=True)
            self.status_file.write_text(json.dumps(self.status()) + "\n", encoding="utf-8")
        except OSError:
            pass

    def uninstall(self) -> None:
        if self.module.__dict__.get("forward") is self:
            del self.module.__dict__["forward"]
        self.module.__dict__.pop(OBSERVED_ATTR, None)


def observe_eager_forward(
    target: Any,
    backend: Callable[..., Any],
    *,
    compile_fn: Callable[..., Any],
    max_calls: int = 16,
    arm_file: str | Path | None = None,
    status_file: str | Path | None = None,
) -> EagerForwardObserver | None:
    """Install an :class:`EagerForwardObserver` on the module behind a ``torch.compile`` target.

    Idempotent per module instance: a runtime compiling the same forward once
    per batch size gets one observer.  Returns ``None`` if ``target`` does not
    run a module's forward.  ``compile_fn`` must be the real ``torch.compile``
    (not a hook replacing it).
    """
    module = compiled_module(target)
    if module is None:
        return None
    existing = module.__dict__.get(OBSERVED_ATTR)
    if existing is not None:
        return existing
    observer = EagerForwardObserver(module, backend, compile_fn=compile_fn, max_calls=max_calls, arm_file=arm_file,
                                    status_file=status_file)
    module.__dict__[OBSERVED_ATTR] = observer
    module.__dict__["forward"] = observer
    return observer


# --------------------------------------------------------------------------- #
# Offline post-processing (pure Python)                                       #
# --------------------------------------------------------------------------- #
def load_fragments(output_dir: str | Path) -> tuple[dict[str, FragmentSpec], list[FragmentCall]]:
    """Fragment specs (``*.fragment.json`` + ``*.simgraph.json``) and the call log of one capture dir."""
    root = Path(output_dir)
    specs: dict[str, FragmentSpec] = {}
    for frag in sorted(root.glob(f"*{FRAGMENT_SUFFIX}")):
        data = json.loads(frag.read_text(encoding="utf-8"))
        graph_path = root / f"{data['fragment_id']}.simgraph.json"
        if graph_path.exists():
            specs[data["fragment_id"]] = FragmentSpec.from_dict(data, SimGraph.load(graph_path))
    calls: list[FragmentCall] = []
    log = root / CALLS_NAME
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                calls.append(FragmentCall.from_dict(json.loads(line)))
    return specs, calls


def stitch_capture(
    output_dir: str | Path,
    *,
    model_name: str = "",
    framework: str | None = None,
    source_frontend: str | None = None,
    fold: bool = True,
    fold_min_block_size: int = 4,
    decode_max_tokens: int | None = None,
    extra_report: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Stitch one capture dir into ``model.simgraph.json``; returns (and writes) the stitch report.

    Torch-free.  ``framework`` / ``source_frontend`` default to the values the
    hook recorded in ``manifest.json``; there is no framework fallback, so a
    capture without a manifest needs ``framework=``.  ``decode_max_tokens``
    (the most sequences the workload decodes at once) labels forwards whose
    graph has no ``lm_head`` (see :func:`~roofsim.frontends.fragment_stitch.forward_phase`).
    Calls of fragments whose
    conversion failed are dropped (they are reported); see :mod:`roofsim.frontends.fragment_stitch` for the method.
    """
    root = Path(output_dir)
    specs, calls = load_fragments(root)
    manifest = load_manifest(root) if (root / MANIFEST_NAME).exists() else {}
    framework = framework or manifest.get("framework")
    if not framework:
        raise ValueError(f"{root}: no framework recorded in the manifest; pass framework= explicitly")
    framework = str(framework)
    source = str(source_frontend or manifest.get("source_frontend") or _source_frontend(framework))
    failed = sorted(e.get("file") or str(e.get("index")) for e in manifest.get("subgraphs", ())
                    if e.get("status") != "ok")
    known = [c for c in calls if c.fragment_id in specs]
    forwards = split_forwards(known, {k: v.frame_id for k, v in specs.items()})
    result = build_model_graph(
        specs, forwards, graph_id=f"{framework}_online_model", model_name=model_name, source_frontend=source,
        fold=fold, fold_min_block_size=fold_min_block_size, decode_max_tokens=decode_max_tokens,
    )
    report: dict[str, Any] = {
        "framework": framework,
        "num_fragments": len(specs),
        "num_fragments_failed": len(failed),
        "failed_fragments": failed,
        "num_calls_traced": len(calls),
        "num_calls_dropped": len(calls) - len(known),
        "num_forwards": len(forwards),
        "fragment_nodes_before": {
            "total": sum(len(s.graph.nodes) for s in specs.values()),
            "max_per_fragment": max((len(s.graph.nodes) for s in specs.values()), default=0),
            "fragments_with_zero_nodes": sum(1 for s in specs.values() if not s.graph.nodes),
        },
        **result.report,
        **dict(extra_report or {}),
    }
    if result.graph is not None:
        result.graph.save(root / MODEL_GRAPH_NAME)
        report["model_graph"] = MODEL_GRAPH_NAME
    if result.unfolded is not None:
        result.unfolded.save(root / MODEL_UNFOLDED_NAME)
        report["model_graph_unfolded"] = MODEL_UNFOLDED_NAME
    (root / STITCH_REPORT_NAME).write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return report


def load_manifest(output_dir: str | Path) -> Mapping[str, Any]:
    return json.loads((Path(output_dir) / MANIFEST_NAME).read_text(encoding="utf-8"))


__all__ = [
    "CALLS_NAME",
    "EagerForwardObserver",
    "MANIFEST_NAME",
    "MODEL_GRAPH_NAME",
    "MODEL_UNFOLDED_NAME",
    "STITCH_REPORT_NAME",
    "RoofSimCaptureBackend",
    "compiled_module",
    "load_fragments",
    "load_manifest",
    "make_roofsim_compile_backend",
    "observe_eager_forward",
    "stitch_capture",
    "weight_key_from_source",
]
