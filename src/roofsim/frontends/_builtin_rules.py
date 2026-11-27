"""Built-in canonical op mapping tables (``aten``, ``vllm``, ``sglang``, ``roofsim``).

Pure standard library.  Op names follow the ``namespace::op`` convention used
by ``torch.ops`` overloads (``aten::linear``, ``vllm::unified_attention``).
Frontends normalise FX call targets into candidate names (see
``roofsim.frontends.fx_capture.candidate_names``): torch Python functions,
``Tensor`` methods and ``operator`` builtins are aliased to ``aten::<name>``,
and trailing in-place ``_`` / ``.overload`` suffixes are stripped as
additional, lower-priority candidates.  The tables therefore only need the
base ``aten::<name>`` spelling.

``module::<python.module>.<Class>`` rules name runtime layer classes; FX
capture collapses every call of such a layer into one canonical node (see
:mod:`roofsim.frontends.module_scopes`).  They were derived from offline
captures of real SGLang 0.5.22 and vLLM 0.34.0 models (``tests/model_suite``)
and only name *generic* layer classes shared by many models -- never a model
family.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from roofsim.frontends.op_registry import OpMappingRule
from roofsim.ir.simgraph import OpType

# --------------------------------------------------------------------------- #
# Attribute extractors.  They receive a frontend context exposing             #
# ``inputs`` / ``outputs`` / ``weights`` (lists of TensorMeta), ``kwargs`` and #
# ``base_name``; they must never raise for well-formed graphs.                 #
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


def _kind_extractor(key: str, rename: dict[str, str] | None = None) -> Callable[[Any], dict[str, Any]]:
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


def _rules(
    names: Iterable[str],
    op: OpType,
    framework: str,
    *,
    namespace: str = "aten",
    extractor: Callable[[Any], dict[str, Any]] | None = None,
    **default_attributes: Any,
) -> list[OpMappingRule]:
    return [
        OpMappingRule(
            target_pattern=f"{namespace}::{name}",
            canonical_op=op,
            framework=framework,
            attribute_extractor=extractor,
            default_attributes=dict(default_attributes),
        )
        for name in names
    ]


def _skip(names: Iterable[str], framework: str, namespace: str = "aten") -> list[OpMappingRule]:
    return [
        OpMappingRule(target_pattern=f"{namespace}::{name}", framework=framework, skip=True)
        for name in names
    ]


# --------------------------------------------------------------------------- #
# aten / core torch                                                           #
# --------------------------------------------------------------------------- #
def aten_rules() -> list[OpMappingRule]:
    fw = "aten"
    rules: list[OpMappingRule] = []
    rules += _rules(
        ["linear", "matmul", "mm", "bmm", "addmm", "baddbmm", "addbmm", "einsum",
         "_scaled_mm", "addmv", "mv", "_int_mm"],
        OpType.GEMM, fw,
    )
    rules += _rules(
        ["scaled_dot_product_attention", "_scaled_dot_product_flash_attention",
         "_scaled_dot_product_flash_attention_for_cpu", "_scaled_dot_product_efficient_attention",
         "_scaled_dot_product_cudnn_attention", "_flash_attention_forward",
         "_efficient_attention_forward"],
        OpType.ATTENTION, fw, extractor=_attention_attrs,
    )
    rules += _rules(list(_NORM_KIND), OpType.NORM, fw,
                    extractor=_kind_extractor("norm_kind", _NORM_KIND))
    # Any namespaced "*rms_norm* / *rmsnorm* / *layer_norm*" custom kernel.
    rules.append(
        OpMappingRule(
            target_pattern=r"(?i)[\w.]+::\w*(rms|layer)_?norm\w*",
            canonical_op=OpType.NORM,
            framework=fw,
            match="regex",
        )
    )
    rules += _rules(
        ["silu", "gelu", "relu", "relu6", "softmax", "_softmax", "log_softmax", "_log_softmax",
         "sigmoid", "tanh", "hardswish", "hardsigmoid", "mish", "leaky_relu", "elu", "selu",
         "celu", "softplus", "glu", "_safe_softmax"],
        OpType.ACTIVATION, fw, extractor=_kind_extractor("activation_kind"),
    )
    rules += _rules(
        ["add", "sub", "rsub", "mul", "div", "true_divide", "truediv", "floor_divide",
         "floordiv", "pow", "rsqrt", "sqrt", "exp", "log", "neg", "abs", "reciprocal",
         "mean", "sum", "amax", "amin", "max", "min", "maximum", "minimum", "var", "std",
         "where", "masked_fill", "clamp", "clamp_min", "clamp_max", "triu", "tril", "cos",
         "sin", "cat", "stack", "copy", "_to_copy", "to", "type_as", "float", "half",
         "bfloat16", "eq", "ne", "lt", "le", "gt", "ge", "logical_and", "logical_or",
         "logical_not", "bitwise_and", "bitwise_or", "cumsum", "repeat", "repeat_interleave",
         "erf", "square", "lerp", "addcmul", "addcdiv", "fill", "zero", "roll", "pad",
         "constant_pad_nd", "polar", "view_as_complex", "view_as_real", "bitwise_not",
         "bitwise_xor", "logical_xor", "sign", "floor", "ceil", "round", "trunc", "isnan",
         "isinf", "nan_to_num", "outer", "avg_pool1d", "avg_pool2d", "avg_pool3d",
         "adaptive_avg_pool1d", "adaptive_avg_pool2d", "adaptive_avg_pool3d",
         "_adaptive_avg_pool2d", "max_pool1d", "max_pool2d", "max_pool3d",
         "adaptive_max_pool2d", "pixel_shuffle", "pixel_unshuffle", "prod", "all", "any",
         "argmax", "argmin", "logsumexp"],
        OpType.ELEMENTWISE, fw, extractor=_kind_extractor("elementwise_kind"),
    )
    rules += _rules(
        ["conv1d", "conv2d", "conv3d", "convolution", "_convolution", "conv_transpose1d",
         "conv_transpose2d", "conv_transpose3d"],
        OpType.GEMM, fw, extractor=_conv_attrs,
    )
    # Unknown in-place aten ops (``aten::foo_``) are treated as elementwise.
    rules.append(
        OpMappingRule(target_pattern="aten::*_", canonical_op=OpType.ELEMENTWISE,
                      framework=fw, match="glob",
                      attribute_extractor=_kind_extractor("elementwise_kind"))
    )
    rules += _rules(["embedding", "embedding_bag", "_embedding_bag"], OpType.EMBEDDING, fw)
    rules += _rules(
        ["topk", "gather", "index_select", "index", "take", "take_along_dim", "scatter",
         "scatter_add", "scatter_reduce", "index_add", "index_put", "index_copy", "sort",
         "argsort", "masked_select", "nonzero"],
        OpType.SPARSE_INDEXER, fw, extractor=_kind_extractor("indexer_kind"),
    )
    # Shape-only, view, metadata and tensor-factory ops: dropped, tensors pass through.
    rules += _skip(
        ["view", "_unsafe_view", "reshape", "permute", "transpose", "t", "expand", "expand_as",
         "unsqueeze", "squeeze", "flatten", "unflatten", "contiguous", "split",
         "split_with_sizes", "chunk", "unbind", "slice", "select", "narrow", "getitem",
         "alias", "detach", "lift_fresh_copy", "clone", "dropout", "native_dropout",
         "feature_dropout", "sym_size", "sym_numel", "sym_stride", "sym_storage_offset",
         "size", "dim", "item", "numel", "stride", "_local_scalar_dense", "empty", "zeros",
         "ones", "full", "arange", "empty_like", "zeros_like", "ones_like", "full_like",
         "new_empty", "new_zeros", "new_ones", "new_full", "scalar_tensor", "as_strided",
         "movedim", "view_as", "dropout_", "unsafe_split", "_assert_async",
         "_assert_scalar", "_assert_tensor_metadata", "sym_constrain_range",
         "sym_constrain_range_for_size", "_check_is_size", "set_grad_enabled",
         "_set_grad_enabled", "requires_grad_", "is_floating_point", "type", "device",
         "_enter_autocast", "_exit_autocast", "numpy_T", "mT", "mH", "adjoint", "matrix_H",
         "randint", "rand", "randn", "rand_like", "randn_like", "randint_like", "randperm",
         "empty_strided", "new_empty_strided", "lift", "resolve_conj", "resolve_neg",
         "_unsafe_index", "squeeze_copy", "unsqueeze_copy", "view_copy", "t_copy",
         "permute_copy", "transpose_copy", "expand_copy", "slice_copy", "select_copy",
         "alias_copy", "_reshape_alias", "unfold"],
        fw,
    )
    rules += _skip(["getattr", "getitem", "len", "int", "float", "isinstance"], fw, namespace="builtins")
    return rules


# --------------------------------------------------------------------------- #
# vLLM                                                                        #
# --------------------------------------------------------------------------- #
def vllm_rules() -> list[OpMappingRule]:
    fw = "vllm"
    rules: list[OpMappingRule] = []
    for ns in ("vllm", "_C"):
        rules += _rules(
            ["unified_attention", "unified_attention_with_output", "paged_attention_v1",
             "paged_attention_v2", "flash_attn_varlen_func", "mla_decode",
             "merge_attn_states"],
            OpType.ATTENTION, fw, namespace=ns,
        )
        rules += _rules(["rms_norm", "fused_add_rms_norm", "layer_norm",
                         "rms_norm_static_fp8_quant", "fused_add_rms_norm_static_fp8_quant"],
                        OpType.NORM, fw, namespace=ns, norm_kind="rmsnorm")
        rules += _rules(["silu_and_mul", "mul_and_silu", "gelu_and_mul", "gelu_tanh_and_mul",
                         "fatrelu_and_mul", "gelu_new", "gelu_fast", "gelu_quick"],
                        OpType.ACTIVATION, fw, namespace=ns, extractor=_kind_extractor("activation_kind"))
        rules += _rules(["rotary_embedding", "batched_rotary_embedding", "scaled_fp8_quant",
                         "static_scaled_fp8_quant", "dynamic_scaled_fp8_quant",
                         "dynamic_per_token_scaled_fp8_quant", "static_scaled_int8_quant",
                         "dynamic_scaled_int8_quant", "reshape_and_cache",
                         "reshape_and_cache_flash", "concat_and_cache_mla"],
                        OpType.ELEMENTWISE, fw, namespace=ns, extractor=_kind_extractor("elementwise_kind"))
        rules += _rules(["cutlass_scaled_mm", "cutlass_scaled_mm_azp", "gptq_gemm",
                         "gptq_marlin_gemm", "marlin_gemm", "awq_gemm", "fp8_marlin_gemm",
                         "machete_mm", "cutlass_scaled_fp4_mm", "wvSplitK"],
                        OpType.GEMM, fw, namespace=ns)
        rules += _rules(["topk_softmax", "moe_align_block_size", "grouped_topk",
                         "moe_sum"], OpType.MOE_ROUTER, fw, namespace=ns)
        rules += _rules(["moe_forward", "moe_forward_shared", "fused_moe",
                         "fused_experts", "inplace_fused_experts", "outplace_fused_experts"],
                        OpType.MOE_FUSED, fw, namespace=ns)
        rules += _rules(["all_reduce", "outplace_all_reduce", "inplace_all_reduce"],
                        OpType.COLLECTIVE, fw, namespace=ns, collective_kind="all_reduce")
        rules += _rules(["all_gather"], OpType.COLLECTIVE, fw, namespace=ns,
                        collective_kind="all_gather")
        rules += _rules(["reduce_scatter"], OpType.COLLECTIVE, fw, namespace=ns,
                        collective_kind="reduce_scatter")
    # Encoder (ViT) attention wrappers: [batch, seq, heads, dim], no KV cache.
    rules += _rules(["torch_sdpa_wrapper", "flash_attn_maxseqlen_wrapper", "triton_attn_wrapper",
                     "flashinfer_wrapper"], OpType.ATTENTION, fw, namespace="vllm", extractor=_bshd_attention_attrs)
    rules += [
        OpMappingRule("vllm::*_mm", OpType.GEMM, fw, match="glob"),
        OpMappingRule("vllm::*gemm*", OpType.GEMM, fw, match="glob"),
        OpMappingRule("vllm::*attention*", OpType.ATTENTION, fw, match="glob"),
        OpMappingRule("vllm::*all_reduce*", OpType.COLLECTIVE, fw, match="glob",
                      default_attributes={"collective_kind": "all_reduce"}),
        OpMappingRule("vllm::*moe*", OpType.MOE_FUSED, fw, match="glob"),
    ]
    rules += _vllm_module_rules(fw)
    return rules


def _vllm_module_rules(fw: str) -> list[OpMappingRule]:
    """Generic vLLM layer classes (``vllm.model_executor.layers.*``) collapsed into one canonical op each.

    Same contract as :func:`_sglang_module_rules`: norms peel the fused
    residual add off as an ``elementwise`` prologue.
    """
    L = "vllm.model_executor.layers"
    rules = [
        _module_rule(f"{L}.layernorm.{cls}", OpType.NORM, fw, prologue_op=OpType.ELEMENTWISE, norm_kind=kind)
        for cls, kind in (("RMSNorm", "rmsnorm"), ("GemmaRMSNorm", "rmsnorm"), ("LayerNorm", "layernorm"))
    ]
    rules += [
        _module_rule(f"{L}.activation.{cls}", OpType.ACTIVATION, fw, activation_kind=kind)
        for cls, kind in (
            ("SiluAndMul", "silu_and_mul"), ("MulAndSilu", "mul_and_silu"), ("GeluAndMul", "gelu_and_mul"),
            ("SituAndMul", "situ_and_mul"), ("FatreluAndMul", "fatrelu_and_mul"),
            ("SwigluOAIAndMul", "swiglu_oai_and_mul"), ("GELU", "gelu"), ("GELUTanh", "gelu_tanh"),
            ("NewGELU", "gelu"), ("FastGELU", "gelu_fast"), ("QuickGELU", "quick_gelu"),
            ("ReLUSquaredActivation", "relu2"), ("XIELU", "xielu"),
        )
    ]
    rules += [
        _module_rule(f"{L}.rotary_embedding.{mod}.{cls}", OpType.ELEMENTWISE, fw, elementwise_kind="rope")
        for mod, cls in (
            ("base", "RotaryEmbedding"), ("linear_scaling_rope", "LinearScalingRotaryEmbedding"),
            ("ntk_scaling_rope", "NTKScalingRotaryEmbedding"),
            ("dynamic_ntk_scaling_rope", "DynamicNTKScalingRotaryEmbedding"),
            ("dynamic_ntk_alpha_rope", "DynamicNTKAlphaRotaryEmbedding"),
            ("yarn_scaling_rope", "YaRNScalingRotaryEmbedding"),
            ("deepseek_scaling_rope", "DeepseekScalingRotaryEmbedding"),
            ("phi3_long_rope_scaled_rope", "Phi3LongRoPEScaledRotaryEmbedding"),
            ("mrope", "MRotaryEmbedding"), ("gemma4_rope", "Gemma4RotaryEmbedding"),
        )
    ]
    rules += [
        _module_rule(f"{L}.logits_processor.LogitsProcessor", OpType.LM_HEAD, fw, extractor=_lm_head_attrs),
    ]
    return rules


# --------------------------------------------------------------------------- #
# SGLang (+ sgl_kernel, DeepGEMM)                                             #
# --------------------------------------------------------------------------- #
def sglang_rules() -> list[OpMappingRule]:
    fw = "sglang"
    rules: list[OpMappingRule] = []
    for ns in ("sglang", "sgl_kernel"):
        rules += [
            OpMappingRule(f"{ns}::*rmsnorm*", OpType.NORM, fw, match="glob",
                          default_attributes={"norm_kind": "rmsnorm"}),
            OpMappingRule(f"{ns}::*_and_mul", OpType.ACTIVATION, fw, match="glob",
                          attribute_extractor=_kind_extractor("activation_kind")),
            OpMappingRule(f"{ns}::*attention*", OpType.ATTENTION, fw, match="glob"),
            OpMappingRule(f"{ns}::*mla*", OpType.ATTENTION, fw, match="glob",
                          default_attributes={"attention_kind": "mla"}),
            OpMappingRule(f"{ns}::*rope*", OpType.ELEMENTWISE, fw, match="glob",
                          default_attributes={"elementwise_kind": "rope"}),
            OpMappingRule(f"{ns}::*quant*", OpType.ELEMENTWISE, fw, match="glob",
                          default_attributes={"elementwise_kind": "quantize"}),
            OpMappingRule(f"{ns}::*_mm", OpType.GEMM, fw, match="glob"),
            OpMappingRule(f"{ns}::*gemm*", OpType.GEMM, fw, match="glob"),
            OpMappingRule(f"{ns}::*grouped*gemm*", OpType.GROUPED_GEMM, fw, match="glob"),
            OpMappingRule(f"{ns}::*fused_experts*", OpType.MOE_FUSED, fw, match="glob"),
            OpMappingRule(f"{ns}::*topk*", OpType.MOE_ROUTER, fw, match="glob"),
            OpMappingRule(f"{ns}::moe_align_block_size", OpType.MOE_ROUTER, fw),
            OpMappingRule(f"{ns}::*all_reduce*", OpType.COLLECTIVE, fw, match="glob",
                          default_attributes={"collective_kind": "all_reduce"}),
            OpMappingRule(f"{ns}::*all_gather*", OpType.COLLECTIVE, fw, match="glob",
                          default_attributes={"collective_kind": "all_gather"}),
            OpMappingRule(f"{ns}::*reduce_scatter*", OpType.COLLECTIVE, fw, match="glob",
                          default_attributes={"collective_kind": "reduce_scatter"}),
            OpMappingRule(f"{ns}::*all_to_all*", OpType.COLLECTIVE, fw, match="glob",
                          default_attributes={"collective_kind": "all_to_all"}),
        ]
    rules += _sglang_module_rules(fw)
    rules += [
        # DeepGEMM: everything is a GEMM; the longer "*grouped*" glob wins for
        # grouped (MoE) variants by specificity precedence.
        OpMappingRule("deep_gemm::*", OpType.GEMM, fw, match="glob"),
        OpMappingRule("deep_gemm::*grouped*", OpType.GROUPED_GEMM, fw, match="glob"),
        OpMappingRule("deep_gemm::*attention*", OpType.ATTENTION, fw, match="glob"),
        OpMappingRule("deep_gemm::*mqa_logits*", OpType.SPARSE_INDEXER, fw, match="glob"),
    ]
    return rules


def _module_rule(
    qualname: str,
    op: OpType,
    framework: str,
    *,
    prologue_op: OpType | None = None,
    extractor: Callable[[Any], dict[str, Any]] | None = None,
    **default_attributes: Any,
) -> OpMappingRule:
    return OpMappingRule(
        target_pattern=f"module::{qualname}",
        canonical_op=op,
        framework=framework,
        attribute_extractor=extractor,
        default_attributes=dict(default_attributes),
        prologue_op=prologue_op,
    )


def _sglang_module_rules(fw: str) -> list[OpMappingRule]:
    """Generic SGLang layer classes collapsed into one canonical op each.

    Norm layers take the residual stream as an optional second input; their
    ``residual add`` is peeled off as an ``elementwise`` prologue so the TP
    sharding pass still sees the residual join.
    """
    L = "sglang.srt.layers"
    rules = [
        _module_rule(f"{L}.layernorm.{cls}", OpType.NORM, fw, prologue_op=OpType.ELEMENTWISE, norm_kind=kind)
        for cls, kind in (
            ("RMSNorm", "rmsnorm"), ("GemmaRMSNorm", "rmsnorm"), ("Gemma3RMSNorm", "rmsnorm"),
            ("Gemma4RMSNorm", "rmsnorm"), ("RMSNormWithoutScale", "rmsnorm"), ("LayerNorm", "layernorm"),
        )
    ]
    rules += [
        _module_rule(f"{L}.activation.{cls}", OpType.ACTIVATION, fw, activation_kind=kind)
        for cls, kind in (
            ("SiluAndMul", "silu_and_mul"), ("GeluAndMul", "gelu_and_mul"), ("SituAndMul", "situ_and_mul"),
            ("NewGELU", "gelu"), ("QuickGELU", "quick_gelu"), ("ReLU2", "relu2"), ("XIELU", "xielu"),
        )
    ]
    rules += [
        _module_rule(f"{L}.rotary_embedding.{mod}.{cls}", OpType.ELEMENTWISE, fw, elementwise_kind="rope")
        for mod, cls in (
            ("base", "RotaryEmbedding"), ("base", "LinearScalingRotaryEmbedding"),
            ("rope_variant", "DeepseekScalingRotaryEmbedding"), ("rope_variant", "Llama3RotaryEmbedding"),
            ("rope_variant", "DynamicNTKScalingRotaryEmbedding"), ("rope_variant", "DynamicNTKAlphaRotaryEmbedding"),
            ("rope_variant", "Phi3LongRoPEScaledRotaryEmbedding"), ("yarn", "YaRNScalingRotaryEmbedding"),
            ("mrope", "MRotaryEmbedding"), ("mrope", "YaRNScalingMRotaryEmbedding"),
        )
    ]
    rules += [
        _module_rule(f"{L}.moe.topk.TopK", OpType.MOE_ROUTER, fw, extractor=_router_attrs),
        _module_rule(f"{L}.logits_processor.LogitsProcessor", OpType.LM_HEAD, fw, extractor=_lm_head_attrs),
        _module_rule(f"{L}.moe.fused_moe_triton.layer.FusedMoE", OpType.MOE_FUSED, fw, extractor=_experts_attrs),
    ]
    return rules


# --------------------------------------------------------------------------- #
# RoofSim capture stubs                                                       #
# --------------------------------------------------------------------------- #
def roofsim_rules() -> list[OpMappingRule]:
    """Mappings for :mod:`roofsim.frontends.capture_ops` stub ops."""
    fw = "roofsim"
    return [
        OpMappingRule("roofsim_capture::attention", OpType.ATTENTION, fw,
                      attribute_extractor=_capture_attention_attrs),
        OpMappingRule("roofsim_capture::moe_router", OpType.MOE_ROUTER, fw, attribute_extractor=_router_attrs),
        OpMappingRule("roofsim_capture::moe_experts", OpType.MOE_FUSED, fw, attribute_extractor=_experts_attrs),
    ]


BUILTIN_RULE_SETS: dict[str, Callable[[], list[OpMappingRule]]] = {
    "aten": aten_rules,
    "vllm": vllm_rules,
    "sglang": sglang_rules,
    "roofsim": roofsim_rules,
}


def builtin_rule_set(name: str) -> list[OpMappingRule]:
    try:
        factory = BUILTIN_RULE_SETS[name]
    except KeyError:
        raise ValueError(
            f"Unknown built-in rule set {name!r}; available: {sorted(BUILTIN_RULE_SETS)}"
        ) from None
    return factory()
