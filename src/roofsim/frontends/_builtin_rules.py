"""Built-in canonical op mapping tables (``aten``, ``vllm``, ``sglang``).

Pure standard library.  Op names follow the ``namespace::op`` convention used
by ``torch.ops`` overloads (``aten::linear``, ``vllm::unified_attention``).
Frontends normalise FX call targets into candidate names (see
``roofsim.frontends.fx_capture.candidate_names``): torch Python functions,
``Tensor`` methods and ``operator`` builtins are aliased to ``aten::<name>``,
and trailing in-place ``_`` / ``.overload`` suffixes are stripped as
additional, lower-priority candidates.  The tables therefore only need the
base ``aten::<name>`` spelling.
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
    inputs = list(getattr(ctx, "inputs", []))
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
    kwargs = getattr(ctx, "kwargs", {}) or {}
    if isinstance(kwargs.get("is_causal"), bool):
        attrs["is_causal"] = kwargs["is_causal"]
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
         "constant_pad_nd", "polar", "view_as_complex", "view_as_real"],
        OpType.ELEMENTWISE, fw, extractor=_kind_extractor("elementwise_kind"),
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
         "_enter_autocast", "_exit_autocast"],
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
    rules += [
        OpMappingRule("vllm::*_mm", OpType.GEMM, fw, match="glob"),
        OpMappingRule("vllm::*gemm*", OpType.GEMM, fw, match="glob"),
        OpMappingRule("vllm::*attention*", OpType.ATTENTION, fw, match="glob"),
        OpMappingRule("vllm::*all_reduce*", OpType.COLLECTIVE, fw, match="glob",
                      default_attributes={"collective_kind": "all_reduce"}),
        OpMappingRule("vllm::*moe*", OpType.MOE_FUSED, fw, match="glob"),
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
    rules += [
        # DeepGEMM: everything is a GEMM; the longer "*grouped*" glob wins for
        # grouped (MoE) variants by specificity precedence.
        OpMappingRule("deep_gemm::*", OpType.GEMM, fw, match="glob"),
        OpMappingRule("deep_gemm::*grouped*", OpType.GROUPED_GEMM, fw, match="glob"),
        OpMappingRule("deep_gemm::*attention*", OpType.ATTENTION, fw, match="glob"),
        OpMappingRule("deep_gemm::*mqa_logits*", OpType.SPARSE_INDEXER, fw, match="glob"),
    ]
    return rules


BUILTIN_RULE_SETS: dict[str, Callable[[], list[OpMappingRule]]] = {
    "aten": aten_rules,
    "vllm": vllm_rules,
    "sglang": sglang_rules,
}


def builtin_rule_set(name: str) -> list[OpMappingRule]:
    try:
        factory = BUILTIN_RULE_SETS[name]
    except KeyError:
        raise ValueError(
            f"Unknown built-in rule set {name!r}; available: {sorted(BUILTIN_RULE_SETS)}"
        ) from None
    return factory()
