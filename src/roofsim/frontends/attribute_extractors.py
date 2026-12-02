"""Generic attribute extractors referenced **by name** from op-rule packs.

Rule packs (``configs/op_rules/*.json``, see
:mod:`roofsim.frontends.op_registry`) are data; an entry that needs attributes
computed from the captured tensors names an extractor here, e.g.
``{"pattern": "aten::conv2d", "canonical_op": "gemm",
"attribute_extractor": "conv_implicit_gemm"}``.

Every extractor is framework- and model-agnostic: it reads only tensor shapes /
dtypes and call arguments from the frontend context.  The context exposes
``inputs`` / ``outputs`` / ``weights`` (lists of TensorMeta), ``arg_tensors``,
``args``, ``kwargs`` and ``base_name``; extractors must never raise for
well-formed graphs.  Out-of-tree extractors are added with
:func:`register_attribute_extractor`.  Pure standard library.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

AttributeExtractor = Callable[[Any], dict[str, Any]]

# --------------------------------------------------------------------------- #
# Extractor implementations                                                   #
# --------------------------------------------------------------------------- #


def _int_dim(shape: list[Any], index: int) -> int | None:
    try:
        value = shape[index]
    except IndexError:
        return None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _attention_attrs(ctx: Any) -> dict[str, Any]:
    attrs: dict[str, Any] = {}
    # Positional (q, k, v) -- not the de-duplicated ``inputs`` -- so k is v works.
    positional = [t for t in getattr(ctx, "arg_tensors", [])[:3] if t is not None]
    inputs = positional if len(positional) == 3 else list(getattr(ctx, "inputs", []))
    if len(inputs) >= 3 and len(inputs[0].shape) >= 4 and len(inputs[1].shape) >= 4:
        q_heads = _int_dim(inputs[0].shape, -3)
        kv_heads = _int_dim(inputs[1].shape, -3)
        head_dim = _int_dim(inputs[0].shape, -1)
        if q_heads is not None:
            attrs["num_q_heads"] = q_heads
        if kv_heads is not None:
            attrs["num_kv_heads"] = kv_heads
        if head_dim is not None:
            attrs["head_dim"] = head_dim
        if q_heads is not None and kv_heads is not None:
            if kv_heads == q_heads:
                attrs["attention_kind"] = "mha"
            elif kv_heads == 1:
                attrs["attention_kind"] = "mqa"
            else:
                attrs["attention_kind"] = "gqa"
        # [batch, heads, seq, dim] layout: keys per query = the key's seq axis
        # (the cost model's default reads a [batch, seq, ..., feature] cache).
        kv_len = inputs[1].shape[-2]
        if isinstance(kv_len, (int, str)) and not isinstance(kv_len, bool):
            attrs["kv_len"] = kv_len
    # Fused SDPA kernels read only in-step tensors (any cache was already
    # concatenated into K/V upstream); they declare no persistent KV cache.
    attrs["kv_cache_inputs"] = []
    kwargs = getattr(ctx, "kwargs", {}) or {}
    if isinstance(kwargs.get("is_causal"), bool):
        attrs["is_causal"] = kwargs["is_causal"]
    return attrs


def _bshd_attention_attrs(ctx: Any) -> dict[str, Any]:
    """Encoder (ViT) attention over ``[batch, seq, heads, head_dim]`` q / k / v.

    Same attributes as :func:`_attention_attrs` but for the token-major layout
    of runtime ViT wrappers: heads are axis -2 and the keys per query are the
    key's seq axis (-3).  In-step only, so no persistent KV cache.
    """
    attrs: dict[str, Any] = {}
    positional = [t for t in getattr(ctx, "arg_tensors", [])[:3] if t is not None]
    q, k = (positional[0], positional[1]) if len(positional) == 3 else (None, None)
    if q is not None and len(q.shape) == 4 and len(k.shape) == 4:
        q_heads, kv_heads, head_dim = _int_dim(q.shape, -2), _int_dim(k.shape, -2), _int_dim(q.shape, -1)
        for key, value in (("num_q_heads", q_heads), ("num_kv_heads", kv_heads), ("head_dim", head_dim)):
            if value is not None:
                attrs[key] = value
        if q_heads is not None and kv_heads is not None:
            attrs["attention_kind"] = "mha" if kv_heads == q_heads else "mqa" if kv_heads == 1 else "gqa"
        kv_len = k.shape[-3]
        if isinstance(kv_len, (int, str)) and not isinstance(kv_len, bool):
            attrs["kv_len"] = kv_len
    attrs["kv_cache_inputs"] = []
    attrs["is_causal"] = False
    return attrs


def _capture_attention_attrs(ctx: Any) -> dict[str, Any]:
    """Attributes of a ``roofsim_capture::attention`` stub call (literal arguments)."""
    args = list(getattr(ctx, "args", []))
    names = ("num_q_heads", "num_kv_heads", "head_dim", "v_head_dim", "attention_kind", "window_size")
    attrs: dict[str, Any] = {}
    for key, value in zip(names, args[7:13], strict=False):
        if value is not None:
            attrs[key] = value
    window = attrs.pop("window_size", None)
    if isinstance(window, int) and window > 0:
        attrs["window_size"] = window
    # KV caches are the ``[batch, context, feature]`` inputs, which the cost
    # model's default ``kv_cache_inputs`` rule already selects; naming them here
    # would put per-node tensor names into the structural signature.
    if attrs.get("attention_kind") == "mla":
        # Latent attention: the cost model's MLA width is heads * (rank + rope).
        attrs["kv_lora_rank"] = attrs.get("v_head_dim")
        attrs["qk_rope_head_dim"] = int(attrs.get("head_dim", 0)) - int(attrs.get("v_head_dim", 0))
        attrs.pop("head_dim", None)
    return attrs


def _product_expr(dims: list[Any], factor: int = 1) -> int | str:
    """``factor * prod(dims)`` as an int, or a shape expression when dims are symbolic."""
    const = factor
    terms: list[str] = []
    for d in dims:
        if isinstance(d, int) and not isinstance(d, bool):
            const *= d
        else:
            terms.append(f"({d})")
    if not terms:
        return const
    return "*".join([str(const), *terms]) if const != 1 else "*".join(terms)


def _float_inputs(ctx: Any) -> list[Any]:
    return [t for t in getattr(ctx, "inputs", []) if not t.dtype.startswith(("int", "uint", "bool"))]


def _numel_const(shape: list[Any]) -> int | None:
    out = 1
    for d in shape:
        if not isinstance(d, int) or isinstance(d, bool):
            return None
        out *= d
    return out


def _lm_head_attrs(ctx: Any) -> dict[str, Any]:
    """``lm_head``: FLOPs of the projection over the rows actually projected.

    Runtimes prune hidden states to the sampled positions before the
    vocabulary projection, so the FLOPs follow the logits (output) rows, not
    every input token: ``2 * numel(logits) * hidden``.
    """
    outputs = list(getattr(ctx, "outputs", []))
    mats = [t for t in [*getattr(ctx, "weights", []), *_float_inputs(ctx)] if len(t.shape) == 2]
    if not outputs or not mats:
        return {}
    vocab = outputs[0].shape[-1] if outputs[0].shape else None
    matrix = next((m for m in mats if vocab in m.shape), None)
    if matrix is None:
        return {}
    hidden = matrix.shape[1] if matrix.shape[0] == vocab else matrix.shape[0]
    if not isinstance(hidden, int):
        return {}
    return {"flops": _product_expr(list(outputs[0].shape), 2 * hidden)}


def _conv_attrs(ctx: Any) -> dict[str, Any]:
    """Convolution as implicit GEMM: ``2 * numel(output) * (in_channels/groups * kernel)``."""
    outputs = list(getattr(ctx, "outputs", []))
    weights = [t for t in [*getattr(ctx, "weights", []), *_float_inputs(ctx)[1:]] if len(t.shape) >= 3]
    if not outputs or not weights:
        return {}
    per_output = _numel_const(weights[0].shape[1:])
    if per_output is None:
        return {}
    return {"flops": _product_expr(list(outputs[0].shape), 2 * per_output)}


def _router_attrs(ctx: Any) -> dict[str, Any]:
    """``moe_router``: ``top_k`` / ``n_routed_experts`` from the routing outputs' shapes."""
    attrs: dict[str, Any] = {}
    outputs = list(getattr(ctx, "outputs", []))
    ints = [t for t in outputs if t.dtype.startswith(("int", "uint"))]
    if ints and ints[0].shape:
        k = _int_dim(ints[0].shape, -1)
        if k is not None:
            attrs["top_k"] = k
    floats = [t for t in _float_inputs(ctx) if t.shape]
    if floats:
        # (hidden_states?, router_logits): the logits are the narrowest input.
        logits = min(floats, key=lambda t: t.shape[-1] if isinstance(t.shape[-1], int) else 1 << 62)
        e = _int_dim(logits.shape, -1)
        if e is not None:
            attrs["n_routed_experts"] = e
    return attrs


def _experts_attrs(ctx: Any) -> dict[str, Any]:
    """``moe_fused`` expert block over stacked ``[experts, out, in]`` weights.

    ``n_experts`` (incl. fused shared experts) comes from the stacked weights,
    ``top_k`` from the routing indices.  ``flops`` counts only the experts each
    token is routed to: ``2 * tokens * top_k * numel(weights) / n_experts``.
    """
    attrs: dict[str, Any] = {}
    stacked = [w for w in getattr(ctx, "weights", []) if len(w.shape) >= 3]
    experts = _int_dim(stacked[0].shape, 0) if stacked else None
    if experts is not None:
        attrs["n_experts"] = experts
    ints = [t for t in getattr(ctx, "inputs", []) if t.dtype.startswith(("int", "uint")) and t.shape]
    top_k = _int_dim(ints[0].shape, -1) if ints else None
    if top_k is not None:
        attrs["top_k"] = top_k
    floats = [t for t in _float_inputs(ctx) if t.shape]
    per_expert = [_numel_const(w.shape) for w in stacked]
    if experts and top_k and floats and None not in per_expert:
        hidden = max(floats, key=lambda t: t.shape[-1] if isinstance(t.shape[-1], int) else 0)
        total = sum(p for p in per_expert if p is not None)
        attrs["flops"] = _product_expr(list(hidden.shape[:-1]), 2 * top_k * total // experts)
    return attrs


def _kind_extractor(key: str, rename: dict[str, str] | None = None) -> AttributeExtractor:
    table = rename or {}

    def extract(ctx: Any) -> dict[str, Any]:
        base = str(getattr(ctx, "base_name", "")).split("::")[-1].split(".")[0].rstrip("_")
        return {key: table.get(base, base)} if base else {}

    return extract


_NORM_KIND = {
    "layer_norm": "layernorm",
    "native_layer_norm": "layernorm",
    "rms_norm": "rmsnorm",
    "_fused_rms_norm": "rmsnorm",
    "group_norm": "groupnorm",
    "native_group_norm": "groupnorm",
    "batch_norm": "batchnorm",
    "instance_norm": "instancenorm",
}


# --------------------------------------------------------------------------- #
# Name registry                                                               #
# --------------------------------------------------------------------------- #
_EXTRACTORS: dict[str, AttributeExtractor] = {}


def register_attribute_extractor(name: str, extractor: AttributeExtractor, *, replace: bool = False) -> None:
    """Make ``extractor`` available to rule packs as ``"attribute_extractor": name``."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"Attribute extractor name must be a non-empty string, got {name!r}")
    if not callable(extractor):
        raise TypeError(f"Attribute extractor {name!r} must be callable")
    if name in _EXTRACTORS and not replace and _EXTRACTORS[name] is not extractor:
        raise ValueError(f"Attribute extractor {name!r} is already registered")
    _EXTRACTORS[name] = extractor


def get_attribute_extractor(name: str) -> AttributeExtractor:
    """The extractor registered as ``name`` (``ValueError`` if unknown)."""
    try:
        return _EXTRACTORS[name]
    except (KeyError, TypeError):
        raise ValueError(
            f"Unknown attribute extractor {name!r}; registered: {sorted(_EXTRACTORS)}"
        ) from None


def attribute_extractor_name(extractor: AttributeExtractor | None) -> str | None:
    """Registered name of ``extractor`` (``None`` for unregistered callables)."""
    if extractor is None:
        return None
    return next((name for name, fn in _EXTRACTORS.items() if fn is extractor), None)


def list_attribute_extractors() -> list[str]:
    return sorted(_EXTRACTORS)


for _name, _extractor in (
    # Fused SDPA over [batch, heads, seq, head_dim] q / k / v.
    ("attention_bhsd", _attention_attrs),
    # Encoder (ViT) attention over [batch, seq, heads, head_dim] q / k / v.
    ("attention_bshd", _bshd_attention_attrs),
    # roofsim_capture::attention stub call (literal arguments).
    ("capture_attention_stub", _capture_attention_attrs),
    ("lm_head", _lm_head_attrs),
    ("conv_implicit_gemm", _conv_attrs),
    ("moe_router", _router_attrs),
    ("moe_experts", _experts_attrs),
    # ``<kind>_kind`` attribute from the op's base name (``aten::silu`` -> ``silu``).
    ("norm_kind", _kind_extractor("norm_kind", _NORM_KIND)),
    ("activation_kind", _kind_extractor("activation_kind")),
    ("elementwise_kind", _kind_extractor("elementwise_kind")),
    ("indexer_kind", _kind_extractor("indexer_kind")),
):
    register_attribute_extractor(_name, _extractor)
del _name, _extractor
