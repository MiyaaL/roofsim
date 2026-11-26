"""Offline zero-GPU FakeTensor + torch.fx / torch.export capture frontend (Milestone M2-02).

This module imports **no** PyTorch at import time.  ``torch`` is imported lazily
inside the capture functions; if it is missing a clear :class:`ImportError`
pointing at ``pip install roofsim[fx]`` is raised.

Pipeline
--------
1. ``torch.export.export(..., dynamic_shapes=...)`` (non-strict) traces the
   module with FakeTensors -- parameters are fakified, never copied.  If export
   fails (or ``trace_mode="symbolic_trace"``) the module is traced with
   ``torch.fx.symbolic_trace`` semantics and shapes are propagated by a
   FakeTensor interpreter whose inputs carry symbolic sizes.  Modules built
   under ``torch.device("meta")`` are fully supported, so no parameter memory
   is ever allocated.
2. :func:`graph_module_to_simgraph` (shared with the online
   ``torch.compile`` hook) maps every FX node through a
   :class:`~roofsim.frontends.op_registry.CanonicalOpRegistry`.  Skipped ops
   (views, reshapes, getitem, ...) are bypassed in the data-flow edges;
   parameters/buffers consumed by an op become that node's ``weights``.
3. Optionally, structurally repeated blocks are folded into ``LayerGroup``s
   (:mod:`roofsim.frontends.layer_folding`).
"""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from roofsim.frontends.layer_folding import fold_repeated_blocks
from roofsim.frontends.op_registry import CanonicalOpRegistry, OpMappingRule, default_registry
from roofsim.ir.simgraph import (
    DTYPE_DEFAULT_BYTES,
    OpType,
    SimEdge,
    SimGraph,
    SimNode,
    SymbolicEvalError,
    TensorMeta,
    evaluate_shape_expr,
)

TORCH_INSTALL_HINT = (
    "PyTorch is required for FX capture; install the optional extra with `pip install roofsim[fx]`."
)
OFFLINE_SOURCE_FRONTEND = "torch_fx_fake"
TRACE_MODES = ("auto", "export", "symbolic_trace")
_COMPUTE_DTYPES = {"fp4", "fp8", "bf16", "fp16", "fp32", "int8"}
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


def require_torch() -> Any:
    """Import and return ``torch`` or raise an actionable ``ImportError``."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised only without torch
        raise ImportError(TORCH_INSTALL_HINT) from exc
    return torch


class CaptureError(RuntimeError):
    """Raised when a module cannot be traced or converted (or strict mode fails)."""


@dataclass
class CaptureReport:
    """Diagnostics produced alongside a captured SimGraph."""

    trace_mode: str = ""
    num_fx_nodes: int = 0
    num_sim_nodes: int = 0
    num_skipped: int = 0
    op_counts: dict[str, int] = field(default_factory=dict)
    unmapped_ops: dict[str, int] = field(default_factory=dict)
    symbolic_dims: list[str] = field(default_factory=list)
    folded_groups: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_mode": self.trace_mode,
            "num_fx_nodes": self.num_fx_nodes,
            "num_sim_nodes": self.num_sim_nodes,
            "num_skipped": self.num_skipped,
            "op_counts": dict(sorted(self.op_counts.items())),
            "unmapped_ops": dict(sorted(self.unmapped_ops.items())),
            "symbolic_dims": list(self.symbolic_dims),
            "folded_groups": list(self.folded_groups),
            "warnings": list(self.warnings),
        }


@dataclass
class CaptureResult:
    graph: SimGraph
    report: CaptureReport


@dataclass
class FxOpContext:
    """Context handed to ``OpMappingRule.attribute_extractor`` callbacks."""

    fx_node: Any
    candidates: list[str]
    base_name: str
    inputs: list[TensorMeta]
    weights: list[TensorMeta]
    outputs: list[TensorMeta]
    args: list[Any]
    kwargs: dict[str, Any]


# --------------------------------------------------------------------------- #
# Target name normalisation                                                    #
# --------------------------------------------------------------------------- #
_OPERATOR_ALIASES = {
    "iadd": "add", "isub": "sub", "imul": "mul", "itruediv": "truediv",
    "ifloordiv": "floordiv", "matmul": "matmul", "imatmul": "matmul",
}


def _strip_variants(name: str) -> list[str]:
    """``ns::op.overload`` -> [``ns::op.overload``, ``ns::op``, ``ns::op`` w/o trailing ``_``]."""
    out = [name]
    ns, _, op = name.rpartition("::")
    base = op.split(".", 1)[0]
    for variant in (base, base[:-1] if base.endswith("_") and len(base) > 1 else ""):
        if variant:
            full = f"{ns}::{variant}" if ns else variant
            if full not in out:
                out.append(full)
    return out


def candidate_names(fx_node: Any, owner: Any = None) -> list[str]:
    """Candidate registry names for an FX node, most specific first."""
    op = fx_node.op
    target = fx_node.target
    if op == "call_method":
        return _strip_variants(f"aten::{target}")
    if op == "call_module":
        mod = None
        if owner is not None:
            try:
                mod = owner.get_submodule(target)
            except AttributeError:
                mod = None
        cls = type(mod) if mod is not None else None
        if cls is None:
            return [f"module::{target}"]
        return [f"module::{cls.__module__}.{cls.__qualname__}", f"module::{cls.__qualname__}"]
    # call_function
    schema = getattr(target, "_schema", None)
    if schema is not None and hasattr(target, "_overloadname"):  # OpOverload
        overload = target._overloadname
        base = schema.name
        name = base if overload in ("", "default") else f"{base}.{overload}"
        return _strip_variants(name)
    qualified = getattr(target, "_qualified_op_name", None)  # OpOverloadPacket
    if isinstance(qualified, str):
        return _strip_variants(qualified)
    name = getattr(target, "__name__", None) or str(target)
    module = getattr(target, "__module__", None) or ""
    if module in ("_operator", "operator"):
        return _strip_variants(f"aten::{_OPERATOR_ALIASES.get(name, name)}")
    if module == "builtins" or (module == "" and name in ("getattr", "len", "isinstance")):
        return [f"builtins::{name}"]
    if type(target).__name__ == "HigherOrderOperator" or module.startswith("torch._higher_order"):
        return [f"higher_order::{name}"]
    if module == "torch" or module.startswith("torch.") or module == "":
        return _strip_variants(f"aten::{name}")
    qual = getattr(target, "__qualname__", name)
    return [f"{module}::{qual}"]


# --------------------------------------------------------------------------- #
# dtype / shape conversion                                                     #
# --------------------------------------------------------------------------- #
_TORCH_DTYPE_NAMES = {
    "float32": "fp32", "float": "fp32", "float16": "fp16", "half": "fp16",
    "bfloat16": "bf16", "float64": "fp64", "double": "fp64",
    "float8_e4m3fn": "fp8_e4m3", "float8_e4m3fnuz": "fp8_e4m3",
    "float8_e5m2": "fp8_e5m2", "float8_e5m2fnuz": "fp8_e5m2",
    "float8_e8m0fnu": "fp8_e8m0",
    "int8": "int8", "uint8": "uint8", "int16": "int16", "int32": "int32",
    "int64": "int64", "long": "int64", "bool": "bool",
    "float4_e2m1fn_x2": "fp4_e2m1fn_x2",
}


def torch_dtype_to_ir(dtype: Any) -> tuple[str, float | None]:
    """Map a ``torch.dtype`` to ``(ir_dtype, explicit_bytes_per_elem_or_None)``.

    ``bytes_per_elem`` is only set when the IR name's default byte width
    (``DTYPE_DEFAULT_BYTES``) differs from the real element size, so
    ``TensorMeta.nbytes()`` always equals ``numel * itemsize``.
    """
    raw = str(dtype).replace("torch.", "")
    name = _TORCH_DTYPE_NAMES.get(raw, raw)
    itemsize = getattr(dtype, "itemsize", None)
    if itemsize is None:
        return name, None
    if DTYPE_DEFAULT_BYTES.get(name) == float(itemsize):
        return name, None
    return name, float(itemsize)


def _compute_dtype(tensors: Iterable[TensorMeta]) -> str:
    for t in tensors:
        base = t.dtype.split("_", 1)[0]
        if t.dtype in _COMPUTE_DTYPES:
            return t.dtype
        if base in _COMPUTE_DTYPES:
            return base
    return "none"


class _SymbolPrinter:
    """Render sympy size expressions in the IR shape-expression grammar."""

    def __init__(self, names: Mapping[str, str]) -> None:
        self.names = dict(names)
        self.used: dict[str, None] = {}

    def __call__(self, expr: Any) -> str:
        import sympy

        if expr.is_Integer:
            return str(int(expr))
        if expr.is_Symbol:
            name = self.names.get(expr.name, expr.name)
            if not _IDENT.match(name):
                raise SymbolicEvalError(f"invalid symbol name {name!r}")
            self.used[name] = None
            return name
        cls = type(expr).__name__
        if isinstance(expr, sympy.Add):
            return "(" + " + ".join(self(a) for a in expr.args) + ")"
        if isinstance(expr, sympy.Mul):
            return "*".join(self._wrap(a) for a in expr.args)
        if isinstance(expr, sympy.Pow) and expr.exp.is_Integer and int(expr.exp) >= 1:
            return "*".join([self._wrap(expr.base)] * int(expr.exp))
        if cls == "FloorDiv":
            return f"{self._wrap(expr.args[0])}//{self._wrap(expr.args[1])}"
        if cls in ("CleanDiv", "IntTrueDiv"):
            return f"{self._wrap(expr.args[0])}/{self._wrap(expr.args[1])}"
        raise SymbolicEvalError(f"unsupported size expression {expr}")

    def _wrap(self, expr: Any) -> str:
        text = self(expr)
        return text if (expr.is_Atom or text.startswith("(")) else f"({text})"


class _Converter:
    """Converts one FX ``GraphModule`` to a SimGraph (shared offline/online)."""

    def __init__(
        self,
        gm: Any,
        registry: CanonicalOpRegistry,
        *,
        strict: bool,
        weight_placeholders: Mapping[str, str],
        symbol_names: Mapping[str, str],
        report: CaptureReport,
    ) -> None:
        self.torch = require_torch()
        self.gm = gm
        self.registry = registry
        self.strict = strict
        self.weight_placeholders = dict(weight_placeholders)
        self.printer = _SymbolPrinter(symbol_names)
        self.report = report
        self.weight_meta: dict[str, TensorMeta] = {}
        self.weight_owner: dict[str, str] = {}
        self.origins: dict[str, frozenset[tuple[str, str]]] = {}
        self.nodes: list[SimNode] = []
        self.edges: list[SimEdge] = []
        self._edge_keys: set[tuple[str, str, str | None]] = set()

    # -------------------------------------------------------------- tensors
    @staticmethod
    def _value(fx_node: Any) -> Any:
        meta = getattr(fx_node, "meta", {}) or {}
        if "val" in meta:
            return meta["val"]
        return meta.get("example_value")

    def _dim(self, dim: Any) -> int | str:
        torch = self.torch
        if isinstance(dim, int) and not isinstance(dim, bool):
            return int(dim)
        if isinstance(dim, torch.SymInt):
            node = dim.node
            expr = getattr(node, "expr", None)
            hint = None
            try:
                hint = node.hint if getattr(node, "hint", None) is not None else None
            except Exception:  # noqa: BLE001 - best effort
                hint = None
            if expr is not None:
                if getattr(expr, "is_Integer", False):
                    return int(expr)
                try:
                    text = self.printer(expr)
                    evaluate_shape_expr(text, dict.fromkeys(self.printer.used, 7))
                    return text
                except (SymbolicEvalError, ZeroDivisionError, TypeError, ValueError) as exc:
                    if hint is not None:
                        self.report.warnings.append(
                            f"size expression {expr} not representable ({exc}); using hint {hint}"
                        )
                        return int(hint)
                    return str(expr)
            if hint is not None:
                return int(hint)
        try:
            return int(dim)
        except Exception:  # noqa: BLE001
            return str(dim)

    def _tensor_meta(self, name: str, value: Any) -> TensorMeta | None:
        torch = self.torch
        if not isinstance(value, torch.Tensor):
            return None
        dtype, nbytes = torch_dtype_to_ir(value.dtype)
        return TensorMeta(
            name=name,
            shape=[self._dim(d) for d in value.shape],
            dtype=dtype,
            bytes_per_elem=nbytes,
        )

    def _holds_tensor(self, value: Any) -> bool:
        if isinstance(value, self.torch.Tensor):
            return True
        if isinstance(value, (list, tuple)) and not isinstance(value, self.torch.Size):
            return any(self._holds_tensor(v) for v in value)
        return False

    def _tensor_list(self, name: str, value: Any) -> list[TensorMeta]:
        torch = self.torch
        if isinstance(value, torch.Tensor):
            meta = self._tensor_meta(name, value)
            return [meta] if meta is not None else []
        if isinstance(value, (list, tuple)):
            out: list[TensorMeta] = []
            for i, item in enumerate(value):
                meta = self._tensor_meta(f"{name}.{i}", item)
                if meta is not None:
                    out.append(meta)
            return out
        return []

    # ------------------------------------------------------------ traversal
    def _arg_nodes(self, fx_node: Any) -> list[Any]:
        from torch.fx.node import map_arg

        seen: dict[Any, None] = {}
        map_arg((fx_node.args, fx_node.kwargs), lambda n: seen.setdefault(n, None))
        return list(seen)

    def _literal(self, value: Any) -> Any:
        from torch.fx import Node

        if isinstance(value, Node):
            return None
        if isinstance(value, (list, tuple)):
            return [self._literal(v) for v in value]
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        return str(value)

    def _union(self, arg_nodes: Iterable[Any]) -> frozenset[tuple[str, str]]:
        out: set[tuple[str, str]] = set()
        for n in arg_nodes:
            out |= self.origins.get(n.name, frozenset())
        return frozenset(out)

    def _register_weight(self, key: str, fx_node: Any) -> None:
        if key not in self.weight_meta:
            metas = self._tensor_list(key, self._value(fx_node))
            if metas:
                meta = metas[0]
                meta.name = key
                self.weight_meta[key] = meta
        self.origins[fx_node.name] = frozenset({("weight", key)}) if key in self.weight_meta else frozenset()

    def _add_edge(self, src: str, dst: str, tensor_name: str | None) -> None:
        key = (src, dst, tensor_name)
        if key not in self._edge_keys:
            self._edge_keys.add(key)
            self.edges.append(SimEdge(src=src, dst=dst, tensor_name=tensor_name))

    def convert(self) -> tuple[list[SimNode], list[SimEdge]]:
        torch = self.torch
        graph = self.gm.graph
        for fx_node in graph.nodes:
            self.report.num_fx_nodes += 1
            op = fx_node.op
            if op == "placeholder":
                key = self.weight_placeholders.get(fx_node.name)
                if key is not None:
                    self._register_weight(key, fx_node)
                else:
                    self.origins[fx_node.name] = frozenset({("input", fx_node.name)})
                continue
            if op == "get_attr":
                value = self._value(fx_node)
                if value is None:
                    try:
                        value = self.gm.get_parameter(fx_node.target)
                    except AttributeError:
                        try:
                            value = self.gm.get_buffer(fx_node.target)
                        except AttributeError:
                            value = None
                    if value is not None:
                        fx_node.meta["val"] = value
                if isinstance(value, torch.Tensor):
                    self._register_weight(str(fx_node.target), fx_node)
                else:
                    self.origins[fx_node.name] = frozenset()
                continue
            if op == "output":
                continue
            self._convert_call(fx_node)
        return self.nodes, self.edges

    def _convert_call(self, fx_node: Any) -> None:
        arg_nodes = self._arg_nodes(fx_node)
        value = self._value(fx_node)
        outputs = self._tensor_list(fx_node.name, value)
        candidates = candidate_names(fx_node, self.gm)
        rule: OpMappingRule | None = self.registry.resolve(candidates)
        produces_tensor = bool(outputs)
        if (rule is not None and rule.skip) or not produces_tensor:
            # Pass-through: bypass this op in the data-flow graph.  Values that are
            # not tensors (sizes, SymInts, scalars) carry no data dependency.
            if value is not None and not self._holds_tensor(value):
                self.origins[fx_node.name] = frozenset()
            else:
                self.origins[fx_node.name] = self._union(arg_nodes)
            self.report.num_skipped += 1
            return

        inputs: list[TensorMeta] = []
        weights: list[TensorMeta] = []
        tied: list[str] = []
        sources: list[tuple[str, str]] = []
        for arg in arg_nodes:
            origin = self.origins.get(arg.name, frozenset())
            weight_keys = sorted(k for kind, k in origin if kind == "weight")
            activ = [k for kind, k in origin if kind != "weight"]
            for key in weight_keys:
                if key in self.weight_owner:
                    # Tied / shared weight: already owned by an earlier node.  It is
                    # read again here, so it appears as an input (not a weight) to
                    # keep per-op traffic right without double-counting capacity.
                    tied.append(key)
                    inputs.append(self.weight_meta[key])
                else:
                    self.weight_owner[key] = fx_node.name
                    weights.append(self.weight_meta[key])
            if activ or not weight_keys:
                inputs.extend(self._tensor_list(arg.name, self._value(arg)))
                for kind, k in sorted(origin):
                    if kind == "node":
                        sources.append((k, arg.name))

        op_type = rule.canonical_op if rule is not None else OpType.CUSTOM
        attributes: dict[str, Any] = {}
        if rule is None:
            attributes["original_target"] = candidates[0]
            self.report.unmapped_ops[candidates[0]] = self.report.unmapped_ops.get(candidates[0], 0) + 1
        else:
            attributes.update(rule.default_attributes)
            attributes["source_op"] = candidates[0]
            if rule.attribute_extractor is not None:
                ctx = FxOpContext(
                    fx_node=fx_node,
                    candidates=candidates,
                    base_name=candidates[-1],
                    inputs=inputs,
                    weights=weights,
                    outputs=outputs,
                    args=[self._literal(a) for a in fx_node.args],
                    kwargs={k: self._literal(v) for k, v in fx_node.kwargs.items()},
                )
                try:
                    extra = rule.attribute_extractor(ctx) or {}
                    attributes.update(json.loads(json.dumps(extra, default=str)))
                except Exception as exc:  # noqa: BLE001 - extractor bugs must not kill capture
                    self.report.warnings.append(
                        f"attribute_extractor for {candidates[0]} failed: {type(exc).__name__}: {exc}"
                    )
        if tied:
            attributes["tied_weights"] = sorted(set(tied))

        node = SimNode(
            node_id=fx_node.name,
            op_type=op_type,
            name=fx_node.name,
            inputs=inputs,
            weights=weights,
            outputs=outputs,
            compute_dtype=_compute_dtype([*outputs, *inputs, *weights]),
            attributes=attributes,
        )
        self.nodes.append(node)
        self.report.op_counts[op_type.value] = self.report.op_counts.get(op_type.value, 0) + 1
        for src, tensor_name in sources:
            if src != node.node_id:
                self._add_edge(src, node.node_id, tensor_name)
        self.origins[fx_node.name] = frozenset({("node", node.node_id)})


def graph_module_to_simgraph(
    gm: Any,
    *,
    registry: CanonicalOpRegistry | None = None,
    graph_id: str = "fx_captured",
    model_name: str = "",
    source_frontend: str = OFFLINE_SOURCE_FRONTEND,
    strict: bool = False,
    weight_placeholders: Mapping[str, str] | None = None,
    symbol_names: Mapping[str, str] | None = None,
    fold_layers: bool = False,
    fold_min_block_size: int = 4,
    fold_stage: str = "custom",
    report: CaptureReport | None = None,
) -> CaptureResult:
    """Convert an already shape-annotated FX ``GraphModule`` to a canonical SimGraph.

    Each FX node must carry ``meta["val"]`` (torch.export / FakeTensorProp) or
    ``meta["example_value"]`` (TorchDynamo).  ``weight_placeholders`` maps
    placeholder names that are really parameters/buffers to a stable weight
    key; ``get_attr`` tensors are always treated as weights.
    """
    reg = registry if registry is not None else default_registry()
    rep = report if report is not None else CaptureReport()
    conv = _Converter(
        gm,
        reg,
        strict=strict,
        weight_placeholders=weight_placeholders or {},
        symbol_names=symbol_names or {},
        report=rep,
    )
    nodes, edges = conv.convert()
    if strict and rep.unmapped_ops:
        raise CaptureError(
            "Strict capture: unmapped ops " + ", ".join(f"{k} (x{v})" for k, v in sorted(rep.unmapped_ops.items()))
        )
    symbols = list(conv.printer.used)
    graph = SimGraph(
        graph_id=graph_id,
        model_name=model_name or graph_id,
        source_frontend=source_frontend,
        symbolic_dims={name: name for name in symbols},
        nodes=nodes,
        edges=edges,
    )
    errors = graph.validate()
    if errors:
        raise CaptureError("Captured SimGraph is invalid: " + "; ".join(errors))
    if fold_layers:
        graph = fold_repeated_blocks(graph, min_block_size=fold_min_block_size, stage=fold_stage)
        rep.folded_groups = [g.to_dict() for g in graph.layer_groups]
    rep.symbolic_dims = symbols
    rep.num_sim_nodes = len(graph.nodes)
    return CaptureResult(graph=graph, report=rep)


# --------------------------------------------------------------------------- #
# Offline capture                                                              #
# --------------------------------------------------------------------------- #
def _forward_param_names(module: Any) -> list[str]:
    try:
        sig = inspect.signature(module.forward)
    except (TypeError, ValueError):
        return []
    return [
        p.name
        for p in sig.parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]


def _normalize_dynamic_shapes(
    module: Any, example_inputs: Sequence[Any], dynamic_shapes: Any
) -> list[dict[int, Any]]:
    """Return one ``{dim_index: name_or_Dim}`` dict per positional example input."""
    per_input: list[dict[int, Any]] = [{} for _ in example_inputs]
    if dynamic_shapes is None:
        return per_input
    if isinstance(dynamic_shapes, Mapping):
        names = _forward_param_names(module)
        items = []
        for key, spec in dynamic_shapes.items():
            if isinstance(key, int):
                items.append((key, spec))
            elif key in names:
                items.append((names.index(key), spec))
            else:
                raise ValueError(f"dynamic_shapes key {key!r} is not a forward() argument")
    elif isinstance(dynamic_shapes, (list, tuple)):
        items = list(enumerate(dynamic_shapes))
    else:
        raise ValueError("dynamic_shapes must be a mapping or a sequence")
    for index, spec in items:
        if index >= len(per_input) or spec is None:
            continue
        if isinstance(spec, Mapping):
            per_input[index] = {int(d): v for d, v in spec.items() if v is not None}
        elif isinstance(spec, (list, tuple)):
            per_input[index] = {d: v for d, v in enumerate(spec) if v is not None}
        else:
            raise ValueError(f"dynamic shape spec for input {index} must be a mapping or sequence")
    return per_input


def _dim_name(spec: Any) -> str | None:
    if isinstance(spec, str):
        return spec
    name = getattr(spec, "__name__", None)
    return name if isinstance(name, str) and _IDENT.match(name) else None


def _export_dynamic_shapes(torch: Any, per_input: list[dict[int, Any]]) -> tuple[Any, ...] | None:
    if not any(per_input):
        return None
    from torch.export import Dim

    cache: dict[str, Any] = {}
    out = []
    for spec in per_input:
        if not spec:
            out.append(None)
            continue
        converted: dict[int, Any] = {}
        for d, v in spec.items():
            if isinstance(v, str):
                v = cache.setdefault(v, Dim(v))
            converted[d] = v
        out.append(converted)
    return tuple(out)


def _symbol_map_from_inputs(torch: Any, values: Sequence[Any], per_input: list[dict[int, Any]]) -> dict[str, str]:
    names: dict[str, str] = {}
    for value, spec in zip(values, per_input, strict=False):
        if not isinstance(value, torch.Tensor):
            continue
        for d, s in spec.items():
            label = _dim_name(s)
            if label is None or d >= value.dim():
                continue
            size = value.shape[d]
            expr = getattr(getattr(size, "node", None), "expr", None)
            if expr is not None and getattr(expr, "is_Symbol", False):
                names.setdefault(expr.name, label)
    return names


def _trace_export(torch: Any, module: Any, inputs: tuple[Any, ...], per_input: list[dict[int, Any]]) -> tuple[Any, dict[str, str]]:
    ep = torch.export.export(
        module, inputs, dynamic_shapes=_export_dynamic_shapes(torch, per_input), strict=False
    )
    gm = ep.module()
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    values = [n.meta.get("val") for n in placeholders]
    return gm, _symbol_map_from_inputs(torch, values, per_input)


def _trace_symbolic(torch: Any, module: Any, inputs: tuple[Any, ...], per_input: list[dict[int, Any]]) -> tuple[Any, dict[str, str]]:
    import torch.fx as fx
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import (
        DimDynamic,
        ShapeEnv,
        StatelessSymbolicContext,
    )
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    class _FlatTracer(fx.Tracer):
        def is_leaf_module(self, m: Any, qualname: str) -> bool:  # trace through nn.* too
            return False

    tracer = _FlatTracer()
    graph = tracer.trace(module)
    gm = fx.GraphModule(tracer.root, graph)
    mode = FakeTensorMode(shape_env=ShapeEnv(), allow_non_fake_inputs=True)
    fake_inputs = []
    for value, spec in zip(inputs, per_input, strict=False):
        if isinstance(value, torch.Tensor):
            sizes = [
                DimDynamic.DYNAMIC if d in spec else DimDynamic.STATIC for d in range(value.dim())
            ]
            ctx = StatelessSymbolicContext(dynamic_sizes=sizes, constraint_sizes=[None] * value.dim())
            fake_inputs.append(mode.from_tensor(value, symbolic_context=ctx))
        else:
            fake_inputs.append(value)

    class _Prop(FakeTensorProp):
        def get_attr(self, target: Any, args: Any, kwargs: Any) -> Any:
            value = super().get_attr(target, args, kwargs)
            if isinstance(value, torch.Tensor) and not isinstance(value, torch._subclasses.FakeTensor):
                return mode.from_tensor(value, static_shapes=True)
            return value

    _Prop(gm, mode).propagate_dont_convert_inputs(*fake_inputs)
    return gm, _symbol_map_from_inputs(torch, fake_inputs, per_input)


def capture_fx(
    module: Any,
    example_inputs: tuple[Any, ...],
    *,
    graph_id: str = "fx_captured",
    model_name: str = "",
    registry: CanonicalOpRegistry | None = None,
    dynamic_shapes: Mapping[Any, Any] | Sequence[Any] | None = None,
    fold_layers: bool = True,
    fold_min_block_size: int = 4,
    fold_stage: str = "custom",
    strict: bool = False,
    trace_mode: str = "auto",
    source_frontend: str = OFFLINE_SOURCE_FRONTEND,
) -> CaptureResult:
    """Capture ``module`` into a SimGraph and return it with a :class:`CaptureReport`.

    ``dynamic_shapes`` follows ``torch.export`` conventions (keyed by forward
    argument name or position, values ``{dim: Dim}``) but also accepts plain
    strings as dimension names, e.g. ``{"input_ids": {0: "B", 1: "S"}}``; the
    names become symbolic dims in the SimGraph.
    """
    torch = require_torch()
    if trace_mode not in TRACE_MODES:
        raise ValueError(f"trace_mode must be one of {TRACE_MODES}, got {trace_mode!r}")
    inputs = tuple(example_inputs)
    per_input = _normalize_dynamic_shapes(module, inputs, dynamic_shapes)
    report = CaptureReport()
    errors: list[str] = []
    gm = None
    symbol_names: dict[str, str] = {}
    was_training = getattr(module, "training", False)
    if hasattr(module, "eval"):
        module.eval()
    try:
        if trace_mode in ("auto", "export"):
            try:
                gm, symbol_names = _trace_export(torch, module, inputs, per_input)
                report.trace_mode = "export"
            except Exception as exc:  # noqa: BLE001 - fall back to symbolic_trace
                errors.append(f"torch.export: {type(exc).__name__}: {exc}")
                if trace_mode == "export":
                    raise CaptureError(errors[-1]) from exc
        if gm is None:
            try:
                gm, symbol_names = _trace_symbolic(torch, module, inputs, per_input)
                report.trace_mode = "symbolic_trace"
            except Exception as exc:  # noqa: BLE001
                errors.append(f"torch.fx.symbolic_trace: {type(exc).__name__}: {exc}")
                raise CaptureError("FX capture failed: " + " | ".join(errors)) from exc
    finally:
        if was_training and hasattr(module, "train"):
            module.train(True)
    report.warnings.extend(errors)
    return graph_module_to_simgraph(
        gm,
        registry=registry,
        graph_id=graph_id,
        model_name=model_name,
        source_frontend=source_frontend,
        strict=strict,
        symbol_names=symbol_names,
        fold_layers=fold_layers,
        fold_min_block_size=fold_min_block_size,
        fold_stage=fold_stage,
        report=report,
    )


def capture_fx_to_simgraph(
    module: Any,
    example_inputs: tuple[Any, ...],
    *,
    graph_id: str = "fx_captured",
    registry: CanonicalOpRegistry | None = None,
    dynamic_shapes: Mapping[Any, Any] | Sequence[Any] | None = None,
    fold_layers: bool = True,
    strict: bool = False,
    trace_mode: str = "auto",
    **kwargs: Any,
) -> SimGraph:
    """Trace a PyTorch ``nn.Module`` with FakeTensors into a canonical SimGraph.

    See :func:`capture_fx` for the full option set and the capture report.
    Requires the optional dependency ``roofsim[fx]``.
    """
    return capture_fx(
        module,
        example_inputs,
        graph_id=graph_id,
        registry=registry,
        dynamic_shapes=dynamic_shapes,
        fold_layers=fold_layers,
        strict=strict,
        trace_mode=trace_mode,
        **kwargs,
    ).graph


__all__ = [
    "CaptureError",
    "CaptureReport",
    "CaptureResult",
    "FxOpContext",
    "OFFLINE_SOURCE_FRONTEND",
    "TORCH_INSTALL_HINT",
    "candidate_names",
    "capture_fx",
    "capture_fx_to_simgraph",
    "graph_module_to_simgraph",
    "require_torch",
    "torch_dtype_to_ir",
]
