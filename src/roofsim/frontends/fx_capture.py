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

   * Transparent higher-order wrappers (``wrap_with_autocast``,
     ``wrap_with_set_grad_enabled``, ``wrap``) are inlined first, so the ops
     in their bodies are mapped like any other op.
   * Calls of modules matched by a ``module::<python.module>.<Class>`` rule
     are collapsed into one node each (:mod:`roofsim.frontends.module_scopes`).
   * Attribute aliases of one tensor (``layers.0.rope.cache`` and
     ``layers.1.rope.cache`` pointing at the same view) are one key.
     Non-persistent buffers (rotary caches, ``inv_freq``) are *constants*:
     derived tables attached to no node.  Non-parameter views of a read parameter are
     inputs tied to it (capacity counted once per storage); other lifted
     tensors (weights re-laid-out at load time) are *derived weights*.  See
     ``_Converter._classify_weights``.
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
from roofsim.frontends.module_scopes import (
    ModuleScope,
    ScopeEntry,
    look_through,
    parse_module_stack,
    peel_prologue,
    plan_collapse,
)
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
    skipped_ops: dict[str, int] = field(default_factory=dict)
    module_scopes: dict[str, int] = field(default_factory=dict)
    num_collapsed: int = 0
    inlined_wrappers: dict[str, int] = field(default_factory=dict)
    constants: list[str] = field(default_factory=list)
    aliased_weights: dict[str, str] = field(default_factory=dict)
    derived_weights: dict[str, float] = field(default_factory=dict)
    derived_from: dict[str, str] = field(default_factory=dict)
    unread_weights: dict[str, float] = field(default_factory=dict)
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
            "skipped_ops": dict(sorted(self.skipped_ops.items())),
            "module_scopes": dict(sorted(self.module_scopes.items())),
            "num_collapsed": self.num_collapsed,
            "inlined_wrappers": dict(sorted(self.inlined_wrappers.items())),
            "constants": list(self.constants),
            "aliased_weights": dict(self.aliased_weights),
            "derived_weights": dict(self.derived_weights),
            "derived_from": dict(self.derived_from),
            "unread_weights": dict(self.unread_weights),
            "symbolic_dims": list(self.symbolic_dims),
            "folded_groups": list(self.folded_groups),
            "warnings": list(self.warnings),
        }


@dataclass
class CaptureResult:
    graph: SimGraph
    report: CaptureReport
    #: FX node name -> sorted ``(kind, key)`` origins (see ``graph_module_to_simgraph``).
    origins: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    #: SimNode id -> ``(placeholder, input tensor name)`` pairs of the graph inputs it reads.
    node_inputs: dict[str, list[tuple[str, str]]] = field(default_factory=dict)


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
    #: Positional tensor arguments as TensorMeta (``None`` for non-tensors), not
    #: deduplicated: ``sdpa(q, kv, kv)`` yields three entries while ``inputs``
    #: lists each distinct tensor once.
    arg_tensors: list[TensorMeta | None] = field(default_factory=list)
    #: Set for collapsed module scopes: the module path / class and member FX nodes.
    module_path: str = ""
    module_class: str = ""
    members: list[Any] = field(default_factory=list)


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


#: Ops that only change dtype / layout of one tensor (looked through by scope splitting).
#: FX ops that compute a value (Dynamo graphs use ``call_method`` for Tensor methods).
_CALL_OPS = ("call_function", "call_method")

_CAST_OPS = frozenset({
    "aten::to", "aten::_to_copy", "aten::type_as", "aten::float", "aten::half",
    "aten::bfloat16", "aten::contiguous", "aten::clone",
})

#: Higher-order ops that only wrap a body in a context manager; inlined before mapping.
TRANSPARENT_WRAPPERS = frozenset({"wrap_with_autocast", "wrap_with_set_grad_enabled", "wrap"})


def _hop_name(target: Any) -> str | None:
    if type(target).__mro__[1:2] and type(target).__mro__[1].__name__ == "HigherOrderOperator":
        name = getattr(target, "__name__", None)
        return name if isinstance(name, str) else None
    return None


def inline_transparent_wrappers(gm: Any, report: CaptureReport | None = None) -> int:
    """Inline ``wrap_with_autocast`` / ``wrap_with_set_grad_enabled`` / ``wrap`` bodies in place.

    These higher-order ops only scope a context manager (autocast, grad mode)
    around a sub-graph; for performance modelling the body ops are what count.
    Nested wrappers are inlined too.  Returns the number of wrappers inlined.
    ``nn_module_stack`` metadata of the call site is propagated to body nodes
    that lack one.
    """
    count = 0
    pending = True
    while pending:
        pending = False
        for node in list(gm.graph.nodes):
            if node.op == "call_function" and _hop_name(node.target) in TRANSPARENT_WRAPPERS:
                if _inline_one(gm, node, report):
                    count += 1
                    pending = True
    if count:
        gm.graph.eliminate_dead_code()
        gm.recompile()
    return count


def _inline_one(gm: Any, node: Any, report: CaptureReport | None) -> bool:
    """Inline one wrapper call ``node``; returns ``False`` if its shape is not recognised."""
    import operator

    from torch.fx.node import map_arg

    graph = gm.graph
    sub_index = next((i for i, a in enumerate(node.args) if getattr(a, "op", None) == "get_attr"), None)
    if sub_index is None:
        return False
    body: Any = gm
    for part in str(node.args[sub_index].target).split("."):  # nested bodies: "submod_1.submod_0"
        body = getattr(body, part, None)
    if body is None or not hasattr(body, "graph"):
        return False
    operands = list(node.args[sub_index + 1 :])
    placeholders = [n for n in body.graph.nodes if n.op == "placeholder"]
    if len(placeholders) != len(operands):
        return False
    env = dict(zip(placeholders, operands, strict=True))
    stack = node.meta.get("nn_module_stack")
    result: Any = None
    with graph.inserting_before(node):
        for sub in body.graph.nodes:
            if sub.op == "placeholder":
                continue
            if sub.op == "output":
                result = map_arg(sub.args[0], env.__getitem__)
                continue
            if sub.op == "get_attr":
                new = graph.get_attr(f"{node.args[sub_index].target}.{sub.target}")
            else:
                new = graph.node_copy(sub, env.__getitem__)
            if stack and not new.meta.get("nn_module_stack"):
                new.meta["nn_module_stack"] = dict(stack)
            env[sub] = new
    outputs = result if isinstance(result, (list, tuple)) else (result,)
    for user in list(node.users):
        if user.op == "call_function" and user.target is operator.getitem:
            user.replace_all_uses_with(outputs[user.args[1]])
            graph.erase_node(user)
    if node.users:
        node.replace_all_uses_with(outputs[0])
    graph.erase_node(node)
    name = _hop_name(node.target) or "wrap"
    if report is not None:
        report.inlined_wrappers[name] = report.inlined_wrappers.get(name, 0) + 1
    return True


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
        collapse_modules: bool = True,
        constant_placeholders: Iterable[str] = (),
    ) -> None:
        self.torch = require_torch()
        self.constant_placeholders = frozenset(constant_placeholders)
        #: SimNode id -> ``(placeholder, input tensor name)`` pairs: the graph inputs it reads.
        self.node_inputs: dict[str, list[tuple[str, str]]] = {}
        self._input_reads: set[tuple[str, str]] = set()
        self.gm = gm
        self.registry = registry
        self.strict = strict
        self.weight_placeholders = dict(weight_placeholders)
        self.printer = _SymbolPrinter(symbol_names)
        self.report = report
        self.collapse_modules = collapse_modules
        self.weight_meta: dict[str, TensorMeta] = {}
        self.weight_owner: dict[str, str] = {}
        self.constant_keys: set[str] = set()
        self.origins: dict[str, frozenset[tuple[str, str]]] = {}
        self.nodes: list[SimNode] = []
        self.edges: list[SimEdge] = []
        self._edge_keys: set[tuple[str, str, str | None]] = set()
        self._view_key: dict[Any, str] = {}
        self._storage_of: dict[str, Any] = {}
        self._attr_kind: dict[str, str] = {}
        #: weight key -> parameter key it aliases (read as input, capacity counted once).
        self.alias_of: dict[str, str] = {}
        self._tied_keys: set[str] = set()
        #: derived weight key -> (unread) parameter whose storage it views.
        self.derived_from: dict[str, str] = {}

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

    def _storage_info(self, value: Any) -> tuple[Any, Any] | None:
        """``(storage_id, view_id)`` of a real (non-fake) tensor, else ``None``."""
        torch = self.torch
        if not isinstance(value, torch.Tensor) or isinstance(value, torch._subclasses.FakeTensor):
            return None
        try:
            storage = value.untyped_storage()._cdata
            return storage, (storage, value.storage_offset(), tuple(value.shape), tuple(value.stride()))
        except Exception:  # noqa: BLE001 - e.g. tensor subclasses without storage
            return None

    def _register_weight(self, key: str, fx_node: Any, value: Any = None, kind: str = "parameter") -> None:
        info = self._storage_info(value)
        if info is not None:
            key = self._view_key.setdefault(info[1], key)
            self._storage_of[key] = info[0]
        self._attr_kind.setdefault(key, kind)
        if kind == "parameter":
            self._attr_kind[key] = "parameter"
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

    def _attr_value(self, target: str) -> Any:
        for getter in (self.gm.get_parameter, self.gm.get_buffer):
            try:
                return getter(target)
            except AttributeError:
                continue
        obj: Any = self.gm
        try:
            for part in target.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            return None
        return obj

    def _attr_kind_of(self, target: str) -> str:
        """Kind of a ``get_attr`` tensor.

        ``"parameter"``; ``"buffer"`` (persistent, part of the state dict);
        ``"table"`` (non-persistent buffer: a derived lookup table such as a
        rotary cache); ``"constant"`` (a plain tensor attribute lifted by the
        tracer).
        """
        try:
            self.gm.get_parameter(target)
            return "parameter"
        except AttributeError:
            pass
        try:
            self.gm.get_buffer(target)
        except AttributeError:
            return "constant"
        owner_path, _, leaf = target.rpartition(".")
        try:
            owner = self.gm.get_submodule(owner_path) if owner_path else self.gm
        except AttributeError:
            return "buffer"
        return "table" if leaf in getattr(owner, "_non_persistent_buffers_set", ()) else "buffer"

    # ------------------------------------------------------------ main loop
    def convert(self) -> tuple[list[SimNode], list[SimEdge]]:
        torch = self.torch
        graph = self.gm.graph
        calls: list[Any] = []
        for fx_node in graph.nodes:
            self.report.num_fx_nodes += 1
            op = fx_node.op
            if op == "placeholder":
                key = self.weight_placeholders.get(fx_node.name)
                if key is not None:
                    kind = "table" if fx_node.name in self.constant_placeholders else "parameter"
                    self._register_weight(key, fx_node, kind=kind)
                else:
                    self.origins[fx_node.name] = frozenset({("input", fx_node.name)})
                continue
            if op == "get_attr":
                value = self._value(fx_node)
                real = self._attr_value(str(fx_node.target))
                if value is None:
                    value = real
                    if value is not None:
                        fx_node.meta["val"] = value
                if isinstance(value, torch.Tensor):
                    target = str(fx_node.target)
                    self._register_weight(target, fx_node, real, self._attr_kind_of(target))
                else:
                    self.origins[fx_node.name] = frozenset()
                continue
            if op == "output":
                continue
            calls.append(fx_node)
        by_name = {n.name: n for n in calls}
        if self.collapse_modules:
            plan = plan_collapse(self._scope_entries(calls), self._resolve_module_rule)
            self.report.warnings.extend(plan.warnings)
            order = plan.order
            scopes = plan.scopes
        else:
            order, scopes = [n.name for n in calls], {}
        self._classify_weights(order, scopes, by_name)
        for item in order:
            if isinstance(item, tuple):
                scope = scopes[item[1]]
                self._convert_scope(scope, [by_name[m] for m in scope.members])
            else:
                self._convert_call(by_name[item])
        self._finalize_weight_report()
        return self.nodes, self.edges

    def _is_pass_through(self, fx_node: Any) -> bool:
        value = self._value(fx_node)
        if not self._tensor_list(fx_node.name, value):
            return True
        rule = self.registry.resolve(candidate_names(fx_node, self.gm))
        return rule is not None and rule.skip

    def _classify_weights(
        self, order: list[Any], scopes: Mapping[str, ModuleScope], by_name: Mapping[str, Any]
    ) -> None:
        """Decide which registered tensors are weights, aliases or constants.

        Mirrors the conversion walk to find the emitted nodes ("readers") of
        every key, propagating through pass-through ops.  Rules:

        * parameters are weights (first reader owns, later readers see them as
          tied inputs);
        * a non-parameter tensor sharing storage with a *read* parameter (a
          view lifted at trace time) is an *alias*: an input tied to that
          parameter, so capacity is counted once per storage;
        * non-persistent buffers that alias no parameter are *constants*
          (rotary caches, ``inv_freq`` ...): derived lookup tables, attached to
          no node -- streaming a whole table per use would grossly overstate
          HBM traffic -- and listed in ``CaptureReport.constants``;
        * any other non-parameter tensor (a persistent buffer, or a plain
          tensor attribute lifted by the tracer, e.g. a weight re-laid-out at
          load time) is a *derived weight*: a weight like a parameter, listed
          in ``CaptureReport.derived_weights``; ``derived_from`` names the
          unread parameter whose storage it views, if any.

        Parameters never read are listed in ``CaptureReport.unread_weights``,
        so ``sum(weights) == parameter bytes - unread + derived`` always holds.
        """
        readers: dict[str, set[str]] = {}
        reach: dict[str, frozenset[str]] = {}
        for fx_node in self.gm.graph.nodes:
            keys = {k for kind, k in self.origins.get(fx_node.name, ()) if kind == "weight"}
            if keys and fx_node.op in ("get_attr", "placeholder"):
                reach[fx_node.name] = frozenset(keys)

        def gather(nodes: Iterable[Any], skip: set[str] | None = None) -> frozenset[str]:
            out: set[str] = set()
            for n in nodes:
                if skip is None or n.name not in skip:
                    out |= reach.get(n.name, frozenset())
            return frozenset(out)

        for item in order:
            if isinstance(item, tuple):
                members = scopes[item[1]].members
                names = set(members)
                keys = gather((a for m in members for a in self._arg_nodes(by_name[m])), names)
                for k in keys:
                    readers.setdefault(k, set()).add(item[1])
                continue
            fx_node = by_name[item]
            keys = gather(self._arg_nodes(fx_node))
            if self._is_pass_through(fx_node):
                reach[fx_node.name] = keys
            else:
                for k in keys:
                    readers.setdefault(k, set()).add(fx_node.name)

        params_by_storage: dict[Any, list[str]] = {}
        for key, kind in self._attr_kind.items():
            if kind == "parameter" and key in self._storage_of:
                params_by_storage.setdefault(self._storage_of[key], []).append(key)
        for key, kind in self._attr_kind.items():
            if kind == "parameter" or key not in self.weight_meta:
                continue
            siblings = params_by_storage.get(self._storage_of.get(key))
            read = [p for p in siblings or () if p in readers]
            if read:
                self.alias_of[key] = read[0]
            elif siblings:
                self.derived_from[key] = siblings[0]
            elif kind == "table":
                self.constant_keys.add(key)
        self.report.constants = sorted(self.constant_keys)
        self.report.aliased_weights = dict(sorted(self.alias_of.items()))

    def _module_parameters(self) -> list[tuple[str, Any]]:
        try:
            return list(self.gm.named_parameters())
        except Exception:  # noqa: BLE001 - online subgraphs may not own parameters
            return []

    def _finalize_weight_report(self) -> None:
        def nbytes(key: str) -> float:
            return float(self.weight_meta[key].nbytes())

        self.report.derived_from = dict(sorted(self.derived_from.items()))
        self.report.derived_weights = {
            k: nbytes(k)
            for k in sorted(self.weight_owner)
            if self._attr_kind.get(k, "parameter") != "parameter"
        }
        read = set(self.weight_owner) | self._tied_keys
        unread = {
            k: nbytes(k)
            for k, kind in self._attr_kind.items()
            if kind == "parameter" and k in self.weight_meta and k not in read
        }
        # Parameters the traced graph never touches at all (e.g. a vision tower
        # in a text-only decode step) have no get_attr node; list them too.
        for name, param in self._module_parameters():
            info = self._storage_info(param)
            key = self._view_key.get(info[1], name) if info is not None else name
            if key not in read and key not in unread:
                unread[key] = float(param.numel() * param.element_size())
        self.report.unread_weights = dict(sorted(unread.items()))

    # -------------------------------------------------------- module scopes
    def _scope_entries(self, calls: list[Any]) -> list[ScopeEntry]:
        """Scope entries in graph order.

        Only tensor-producing nodes join scopes and only tensor values count as
        dependencies: sizes / SymInts / scalars carry no data dependency.
        """
        tensor_calls = {n.name for n in calls if self._holds_tensor(self._value(n))}
        return [
            ScopeEntry(
                name=fx_node.name,
                stack=parse_module_stack(fx_node.meta.get("nn_module_stack")),
                uses=tuple(a.name for a in self._arg_nodes(fx_node) if a.name in tensor_calls),
                eligible=fx_node.name in tensor_calls,
            )
            for fx_node in calls
        ]

    def _resolve_module_rule(self, candidates: list[str]) -> OpMappingRule | None:
        rule = self.registry.resolve(candidates)
        if rule is None or not rule.is_module_rule or rule.skip:
            return None
        return rule

    def _route_args(
        self, fx_node: Any, arg_nodes: Iterable[Any], *, internal: set[str] | None = None
    ) -> tuple[list[TensorMeta], list[TensorMeta], list[str], list[tuple[str, str]]]:
        """Classify the tensors flowing into ``fx_node`` (see ``_convert_call``).

        ``internal`` names FX nodes of the same collapsed scope; their values
        stay inside the node and are not inputs.
        """
        inputs: list[TensorMeta] = []
        weights: list[TensorMeta] = []
        tied: list[str] = []
        sources: list[tuple[str, str]] = []
        for arg in arg_nodes:
            if internal is not None and arg.name in internal:
                continue
            origin = self.origins.get(arg.name, frozenset())
            weight_keys = sorted(k for kind, k in origin if kind == "weight")
            activ = [k for kind, k in origin if kind != "weight"]
            for key in weight_keys:
                if key in self.constant_keys:
                    continue
                if key in self.alias_of:
                    tied.append(self.alias_of[key])
                    self._tied_keys.add(self.alias_of[key])
                    inputs.append(self.weight_meta[key])
                elif key in self.weight_owner:
                    # Tied / shared weight: already owned by an earlier node.  It is
                    # read again here, so it appears as an input (not a weight) to
                    # keep per-op traffic right without double-counting capacity.
                    tied.append(key)
                    self._tied_keys.add(key)
                    inputs.append(self.weight_meta[key])
                else:
                    self.weight_owner[key] = fx_node.name
                    weights.append(self.weight_meta[key])
            if activ or not weight_keys:
                metas = self._tensor_list(arg.name, self._value(arg))
                inputs.extend(metas)
                for kind, k in sorted(origin):
                    if kind == "node":
                        sources.append((k, arg.name))
                    elif kind == "input":
                        self._input_reads.update((k, t.name) for t in metas)
        return inputs, weights, tied, sources

    def _emit(
        self,
        node_id: str,
        op_type: OpType,
        rule: OpMappingRule | None,
        candidates: list[str],
        inputs: list[TensorMeta],
        weights: list[TensorMeta],
        outputs: list[TensorMeta],
        tied: list[str],
        sources: list[tuple[str, str]],
        ctx: FxOpContext,
        extra_attrs: Mapping[str, Any] | None = None,
    ) -> SimNode:
        attributes: dict[str, Any] = {}
        if rule is None:
            attributes["original_target"] = candidates[0]
            self.report.unmapped_ops[candidates[0]] = self.report.unmapped_ops.get(candidates[0], 0) + 1
        else:
            attributes.update(rule.default_attributes)
            attributes["source_op"] = candidates[0]
            if rule.attribute_extractor is not None:
                try:
                    extra = rule.attribute_extractor(ctx) or {}
                    attributes.update(json.loads(json.dumps(extra, default=str)))
                except Exception as exc:  # noqa: BLE001 - extractor bugs must not kill capture
                    self.report.warnings.append(
                        f"attribute_extractor for {candidates[0]} failed: {type(exc).__name__}: {exc}"
                    )
        attributes.update(extra_attrs or {})
        if tied:
            attributes["tied_weights"] = sorted(set(tied))
        compute_dtype = _compute_dtype([*outputs, *inputs, *weights])
        if compute_dtype == "none" and "flops" not in attributes:
            # Integer / boolean bookkeeping (index casts, position arithmetic) does no
            # floating-point work: bill it as memory traffic only.
            attributes["flops"] = 0
        self.node_inputs[node_id] = sorted(self._input_reads)
        self._input_reads = set()
        node = SimNode(
            node_id=node_id,
            op_type=op_type,
            name=node_id,
            inputs=inputs,
            weights=weights,
            outputs=outputs,
            compute_dtype=compute_dtype,
            attributes=attributes,
        )
        self.nodes.append(node)
        self.report.op_counts[op_type.value] = self.report.op_counts.get(op_type.value, 0) + 1
        for src, tensor_name in sources:
            if src != node.node_id:
                self._add_edge(src, node.node_id, tensor_name)
        return node

    def _convert_call(self, fx_node: Any) -> None:
        arg_nodes = self._arg_nodes(fx_node)
        value = self._value(fx_node)
        outputs = self._tensor_list(fx_node.name, value)
        candidates = candidate_names(fx_node, self.gm)
        rule: OpMappingRule | None = self.registry.resolve(candidates)
        if not outputs and not (rule is not None and rule.skip):
            # In-place kernels returning nothing (``fused_qknorm(q, k)``, ``buf.copy_(x)``):
            # the tensors they write are their outputs.
            outputs = self._written_outputs([fx_node])
        produces_tensor = bool(outputs)
        if (rule is not None and rule.skip) or not produces_tensor:
            # Pass-through: bypass this op in the data-flow graph.  Values that are
            # not tensors (sizes, SymInts, scalars) carry no data dependency.
            if value is not None and not self._holds_tensor(value):
                self.origins[fx_node.name] = frozenset()
            else:
                self.origins[fx_node.name] = self._union(arg_nodes)
            self.report.num_skipped += 1
            label = candidates[-1] if rule is not None and rule.skip else candidates[0]
            self.report.skipped_ops[label] = self.report.skipped_ops.get(label, 0) + 1
            return

        inputs, weights, tied, sources = self._route_args(fx_node, arg_nodes)
        op_type = rule.canonical_op if rule is not None else OpType.CUSTOM
        ctx = FxOpContext(
            fx_node=fx_node,
            candidates=candidates,
            base_name=candidates[-1],
            inputs=inputs,
            weights=weights,
            outputs=outputs,
            args=[self._literal(a) for a in fx_node.args],
            kwargs={k: self._literal(v) for k, v in fx_node.kwargs.items()},
            arg_tensors=[self._arg_tensor(a) for a in fx_node.args],
        )
        self._emit(fx_node.name, op_type, rule, candidates, inputs, weights, outputs, tied, sources, ctx)
        self.origins[fx_node.name] = frozenset({("node", fx_node.name)})
        self._propagate_mutation(fx_node, fx_node.name)

    def _order_inputs(
        self, inputs: list[TensorMeta], args: Iterable[Any], tied: list[str]
    ) -> list[TensorMeta]:
        """Stable-sort a collapsed node's inputs so cost rules see the main operand first.

        Order: floating activations produced by other nodes, floating model
        inputs, tied / aliased weights, then integer / boolean tensors (indices,
        lengths).  Cost rules read ``inputs[0]`` as the token-major activation
        and ``inputs[1]`` as the operand of weight-less GEMMs.
        """
        from_node: set[str] = set()
        for a in args:
            if any(kind == "node" for kind, _ in self.origins.get(a.name, ())):
                from_node.update(t.name for t in self._tensor_list(a.name, self._value(a)))
        tied_names = {self.weight_meta[k].name for k in tied if k in self.weight_meta}

        def rank(t: TensorMeta) -> int:
            if t.dtype.startswith(("int", "uint", "bool")):
                return 3
            if t.name in tied_names or t.name in self.weight_meta:
                return 2
            return 0 if t.name in from_node else 1

        return sorted(inputs, key=rank)

    def _set_member_origins(self, members: list[Any], member_names: set[str], node_id: str) -> None:
        """Origins of a collapsed scope's members.

        Members that compute something (or depend on a computing member) are
        produced by the collapsed node.  Pure pass-through members that only
        re-expose external inputs (``flatten(positions)`` inside a rotary
        layer, say) keep the external origin: a later scope reading them does
        not depend on this node.
        """
        computed: set[str] = set()
        for m in members:
            args = self._arg_nodes(m)
            if not self._is_pass_through(m) or any(a.name in computed for a in args):
                computed.add(m.name)
                self.origins[m.name] = frozenset({("node", node_id)})
            elif self._holds_tensor(self._value(m)):
                self.origins[m.name] = self._union(args)
            else:
                self.origins[m.name] = frozenset()

    def _mutated_args(self, fx_node: Any) -> list[Any]:
        """FX nodes written in place by ``fx_node`` (``out=`` / ``self`` of ``op_``), per its schema."""
        from torch.fx import Node

        schema = None
        if fx_node.op == "call_function":
            schema = getattr(fx_node.target, "_schema", None)
            if schema is None:  # OpOverloadPacket: the default overload's schema
                schema = getattr(getattr(fx_node.target, "default", None), "_schema", None)
        elif fx_node.op == "call_method" and isinstance(fx_node.target, str):
            # ``x.copy_(y)``: the aten op of the same name, ``self`` being args[0].
            packet = getattr(self.torch.ops.aten, fx_node.target, None)
            schema = getattr(getattr(packet, "default", None), "_schema", None)
        if schema is None:
            return []
        out: list[Any] = []
        for i, arg in enumerate(schema.arguments):
            info = arg.alias_info
            if info is None or not info.is_write:
                continue
            value = fx_node.kwargs.get(arg.name)
            if value is None and i < len(fx_node.args) and not arg.kwarg_only:
                value = fx_node.args[i]
            if isinstance(value, Node):
                out.append(value)
        return out

    def _written_outputs(self, members: list[Any], internal: set[str] | None = None) -> list[TensorMeta]:
        """Tensors written in place by ``members`` that live outside them (deduplicated)."""
        out: list[TensorMeta] = []
        seen: set[str] = set()
        for m in members:
            for target in self._mutated_args(m):
                if target.name in seen or (internal is not None and target.name in internal):
                    continue
                seen.add(target.name)
                out.extend(self._tensor_list(target.name, self._value(target)))
        return out

    def _propagate_mutation(self, fx_node: Any, node_id: str) -> None:
        """Make later readers of a buffer written in place depend on the writer.

        ``torch.bmm(a, b, out=buf)`` returns ``buf``; code that keeps reading
        ``buf`` (rather than the op's result) would otherwise lose the data
        dependency.  The written buffer -- and every pass-through view chain
        it was derived from, since views share storage -- now originates from
        ``node_id``.
        """
        origin = frozenset({("node", node_id)})
        stack = list(self._mutated_args(fx_node))
        seen: set[str] = set()
        while stack:
            target = stack.pop()
            if target.name in seen or target.op not in _CALL_OPS:
                continue
            seen.add(target.name)
            self.origins[target.name] = origin
            if self._is_pass_through(target):
                stack.extend(a for a in self._arg_nodes(target) if self._holds_tensor(self._value(a)))
            for user in target.users:
                if user is not fx_node and user.op in _CALL_OPS and self._is_pass_through(user) \
                        and self._holds_tensor(self._value(user)):
                    stack.append(user)

    def _escaping(self, members: list[Any], member_names: set[str]) -> list[Any]:
        """Members whose tensor value is read outside the scope and is computed here.

        Pure pass-through members (views of external inputs) are not outputs:
        they keep their external origin (see :meth:`_set_member_origins`).
        """
        computed: set[str] = set()
        out = []
        for m in members:
            args = self._arg_nodes(m)
            if not self._is_pass_through(m) or any(a.name in computed for a in args):
                computed.add(m.name)
            if m.name in computed and self._holds_tensor(self._value(m)) and any(
                u.name not in member_names and (u.op == "output" or self._holds_tensor(self._value(u)))
                for u in m.users
            ):
                out.append(m)
        # A cast of another escaping member is the same tensor in another dtype
        # (e.g. a fp32 residual sum also exposed as bf16): keep only the source.
        names = {m.name for m in out}
        casts = {m.name: c for m in members if (c := self._cast_source(m)) is not None and c in member_names}
        return [m for m in out if look_through(m.name, casts) == m.name or look_through(m.name, casts) not in names]

    def _arg_tensor(self, arg: Any) -> TensorMeta | None:
        from torch.fx import Node

        if not isinstance(arg, Node):
            return None
        metas = self._tensor_list(arg.name, self._value(arg))
        return metas[0] if len(metas) == 1 else None

    def _cast_source(self, fx_node: Any) -> str | None:
        """Name of the tensor ``fx_node`` merely converts (dtype / layout copy), else ``None``."""
        base = candidate_names(fx_node, self.gm)[-1]
        if base not in _CAST_OPS:
            return None
        tensors = [a for a in self._arg_nodes(fx_node) if self._holds_tensor(self._value(a))]
        return tensors[0].name if len(tensors) == 1 else None

    def _convert_scope(self, scope: ModuleScope, members: list[Any]) -> None:
        rule: OpMappingRule = scope.rule
        member_names = {m.name for m in members}
        if rule.prologue_op is not None:
            uses = {m.name: [a.name for a in self._arg_nodes(m)] for m in members}
            act = {
                m.name: [
                    a.name
                    for a in self._arg_nodes(m)
                    if a.name not in member_names
                    and any(kind != "weight" for kind, _ in self.origins.get(a.name, ()))
                ]
                for m in members
            }
            casts = {}
            for m in members:
                src = self._cast_source(m)
                if src is not None and src in member_names:
                    casts[m.name] = src
            prologue, rest = peel_prologue([m.name for m in members], uses, act, casts)
            if prologue:
                by_name = {m.name: m for m in members}
                self._collapse(
                    scope, [by_name[n] for n in prologue], rule.prologue_op, None, suffix="prologue"
                )
                members = [by_name[n] for n in rest]
        self._collapse(scope, members, rule.canonical_op, rule)

    def _collapse(
        self,
        scope: ModuleScope,
        members: list[Any],
        op_type: OpType,
        rule: OpMappingRule | None,
        *,
        suffix: str = "",
    ) -> None:
        member_names = {m.name for m in members}
        escaping = self._escaping(members, member_names)
        outputs: list[TensorMeta] = []
        for m in escaping:
            outputs.extend(self._tensor_list(m.name, self._value(m)))
        self.report.num_collapsed += len(members)
        written = False
        if not outputs:
            outputs = self._written_outputs(members, member_names)
            written = bool(outputs)
        if not outputs:
            # Nothing observable leaves the scope (e.g. a pure in-place cache write):
            # treat it like a skipped op.
            union = self._union(a for m in members for a in self._arg_nodes(m) if a.name not in member_names)
            for m in members:
                self.origins[m.name] = union
            self.report.num_skipped += len(members)
            return
        seen: dict[Any, None] = {}
        for m in members:
            for a in self._arg_nodes(m):
                if a.name not in member_names:
                    seen.setdefault(a, None)
        inputs, weights, tied, sources = self._route_args(members[0], seen, internal=member_names)
        if written:
            # An output buffer the scope only writes into is not read.
            targets = {o.name for o in outputs}
            inputs = [t for t in inputs if t.name not in targets]
        inputs = self._order_inputs(inputs, seen, tied)
        last = escaping[-1] if escaping else members[-1]
        node_id = last.name if not suffix else f"{last.name}_{suffix}"
        candidates = list(scope.candidates)
        ctx = FxOpContext(
            fx_node=last,
            candidates=candidates,
            base_name=candidates[-1],
            inputs=inputs,
            weights=weights,
            outputs=outputs,
            args=[],
            kwargs={},
            module_path=scope.path,
            module_class=scope.qualname,
            members=list(members),
        )
        extra = {"module_path": scope.path}
        if rule is None:
            extra["source_op"] = candidates[0]
            extra["module_part"] = suffix
        node = self._emit(
            node_id,
            op_type,
            rule if rule is not None else _PrologueRule(op_type),
            candidates,
            inputs,
            weights,
            outputs,
            tied,
            sources,
            ctx,
            extra,
        )
        self._set_member_origins(members, member_names, node.node_id)
        if written:
            for m in members:
                self._propagate_mutation(m, node.node_id)
        if not suffix:  # count module calls, not the pieces a split call emits
            key = candidates[0]
            self.report.module_scopes[key] = self.report.module_scopes.get(key, 0) + 1


class _PrologueRule(OpMappingRule):
    """Synthetic rule used for the peeled prologue of a module scope."""

    def __init__(self, op_type: OpType) -> None:
        super().__init__(target_pattern="module::<prologue>", canonical_op=op_type, framework="roofsim")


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
    constant_placeholders: Iterable[str] = (),
    fold_layers: bool = False,
    fold_min_block_size: int = 4,
    fold_stage: str = "custom",
    report: CaptureReport | None = None,
    collapse_modules: bool = True,
) -> CaptureResult:
    """Convert an already shape-annotated FX ``GraphModule`` to a canonical SimGraph.

    Each FX node must carry ``meta["val"]`` (torch.export / FakeTensorProp) or
    ``meta["example_value"]`` (TorchDynamo).  ``weight_placeholders`` maps
    placeholder names that are really parameters/buffers to a stable weight
    key; ``get_attr`` tensors are weights, aliases or constants (see the
    module docstring).  ``constant_placeholders`` (a subset of
    ``weight_placeholders``) are derived lookup tables (rotary caches ...):
    constants attached to no node.  ``CaptureResult.origins`` maps every FX
    node name to what produced its value (``("node", id)``, ``("input",
    placeholder)`` or ``("weight", key)``) and ``CaptureResult.node_inputs``
    the input placeholders each SimNode reads, for callers that relate a
    graph's inputs and outputs to its SimNodes (online fragment stitching).
    ``collapse_modules=False`` disables ``module::`` scope collapsing.
    Transparent higher-order wrappers are inlined into ``gm`` in place.
    """
    reg = registry if registry is not None else default_registry()
    rep = report if report is not None else CaptureReport()
    inline_transparent_wrappers(gm, rep)
    conv = _Converter(
        gm,
        reg,
        strict=strict,
        weight_placeholders=weight_placeholders or {},
        symbol_names=symbol_names or {},
        report=rep,
        collapse_modules=collapse_modules,
        constant_placeholders=constant_placeholders,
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
    return CaptureResult(graph=graph, report=rep, origins={k: sorted(v) for k, v in conv.origins.items()},
                         node_inputs=conv.node_inputs)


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
    collapse_modules: bool = True,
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
        collapse_modules=collapse_modules,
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
    "TRANSPARENT_WRAPPERS",
    "candidate_names",
    "capture_fx",
    "capture_fx_to_simgraph",
    "graph_module_to_simgraph",
    "inline_transparent_wrappers",
    "require_torch",
    "torch_dtype_to_ir",
]
