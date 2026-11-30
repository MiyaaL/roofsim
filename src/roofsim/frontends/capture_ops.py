"""Offline capture stub ops (``roofsim_capture::*``) for runtime-only kernels.

Production runtimes call attention through a stateful backend (paged KV pool,
scheduler metadata) that cannot run offline.  A capture harness replaces that
backend with :func:`attention`, a ``torch.library`` custom op with a fake
(shape-only) implementation.  It records exactly what the cost model needs:

* ``q`` / ``k`` / ``v`` -- this step's token-flattened ``[tokens, heads*dim]``
  activations (``k`` / ``v`` may be ``None``, e.g. MLA reuses the latent);
* ``q_rope`` / ``k_rope`` -- optional decoupled rotary parts (MLA);
* ``k_cache`` / ``v_cache`` -- ``[batch, context, kv_heads*dim]`` tensors that
  declare the KV cache read by the step (``v_cache`` is ``None`` when V shares
  the K cache, as in MLA's latent cache);
* head counts, head dims, ``attention_kind`` and ``window_size`` as literals.

Runtimes whose MoE routing / expert kernels sit behind a non-module API
(native top-k kernels, fused expert kernels) use :func:`moe_router` and
:func:`moe_experts` the same way:

* ``moe_router(router_logits, correction_bias, top_k)`` -> ``(topk_weights
  float32 [tokens, top_k], topk_ids int32 [tokens, top_k])``; the optional
  ``correction_bias`` is the routing bias parameter (it becomes a weight);
* ``moe_experts(hidden, topk_weights, topk_ids, w13, w2, w13_bias, w2_bias)``
  -> ``[tokens, hidden]`` over stacked ``[experts, out, in]`` expert weights.

The ops are mapped by the built-in ``roofsim`` rule set
(:mod:`roofsim.frontends._builtin_rules`) to canonical ``attention`` /
``moe_router`` / ``moe_fused`` nodes.  They are never executed for real:
calling them outside a fake / meta trace raises.

Importing this module does not import PyTorch; call :func:`register` first.
"""

from __future__ import annotations

from typing import Any

NAMESPACE = "roofsim_capture"
ATTENTION_OP = f"{NAMESPACE}::attention"
MOE_ROUTER_OP = f"{NAMESPACE}::moe_router"
MOE_EXPERTS_OP = f"{NAMESPACE}::moe_experts"
ATTENTION_KINDS = ("mha", "gqa", "mqa", "mla", "sparse")

#: Explicit schema (this module uses postponed annotations, so it cannot be inferred).
ATTENTION_SCHEMA = (
    "(Tensor q, Tensor? k, Tensor? v, Tensor k_cache, Tensor? v_cache, Tensor? q_rope, "
    "Tensor? k_rope, int num_q_heads, int num_kv_heads, int head_dim, int v_head_dim, "
    "str attention_kind, int window_size) -> Tensor"
)

MOE_ROUTER_SCHEMA = "(Tensor router_logits, Tensor? correction_bias, int top_k) -> (Tensor, Tensor)"
MOE_EXPERTS_SCHEMA = (
    "(Tensor hidden_states, Tensor topk_weights, Tensor topk_ids, Tensor w13, Tensor w2, "
    "Tensor? w13_bias, Tensor? w2_bias) -> Tensor"
)

_REGISTERED: dict[str, Any] = {}


def _stub(name: str) -> Any:
    def run(*args: Any) -> Any:
        raise RuntimeError(f"{NAMESPACE}::{name} is a capture stub and only runs under fake / meta tensors")

    return run


def register() -> Any:
    """Register the ``roofsim_capture`` ops (idempotent) and return the attention op."""
    if "attention" in _REGISTERED:
        return _REGISTERED["attention"]
    from roofsim.frontends.fx_capture import require_torch

    torch = require_torch()
    existing = getattr(getattr(torch.ops, NAMESPACE, None), "attention", None)
    if existing is not None:  # registered by an earlier import of a reloaded module
        _REGISTERED["attention"] = existing
        return existing

    def _attention(q, k, v, k_cache, v_cache, q_rope, k_rope, num_q_heads, num_kv_heads, head_dim,
                   v_head_dim, attention_kind, window_size):
        raise RuntimeError(f"{ATTENTION_OP} is a capture stub and only runs under fake / meta tensors")

    op = torch.library.custom_op(ATTENTION_OP, mutates_args=(), schema=ATTENTION_SCHEMA)(_attention)

    @op.register_fake
    def _(q, k, v, k_cache, v_cache, q_rope, k_rope, num_q_heads, num_kv_heads, head_dim, v_head_dim,
          attention_kind, window_size):
        return q.new_empty(q.shape[0], num_q_heads * v_head_dim)

    _REGISTERED["attention"] = op
    return op


def register_moe() -> tuple[Any, Any]:
    """Register the ``roofsim_capture`` MoE stub ops (idempotent); returns ``(router, experts)``."""
    if "moe_router" in _REGISTERED:
        return _REGISTERED["moe_router"], _REGISTERED["moe_experts"]
    from roofsim.frontends.fx_capture import require_torch

    torch = require_torch()
    ns = getattr(torch.ops, NAMESPACE, None)
    existing = (getattr(ns, "moe_router", None), getattr(ns, "moe_experts", None))
    if None not in existing:
        _REGISTERED["moe_router"], _REGISTERED["moe_experts"] = existing
        return existing

    router = torch.library.custom_op(MOE_ROUTER_OP, mutates_args=(), schema=MOE_ROUTER_SCHEMA)(_stub("moe_router"))

    @router.register_fake
    def _(router_logits, correction_bias, top_k):
        tokens = router_logits.shape[0]
        return (router_logits.new_empty(tokens, top_k, dtype=torch.float32),
                router_logits.new_empty(tokens, top_k, dtype=torch.int32))

    experts = torch.library.custom_op(MOE_EXPERTS_OP, mutates_args=(), schema=MOE_EXPERTS_SCHEMA)(
        _stub("moe_experts"))

    @experts.register_fake
    def _(hidden_states, topk_weights, topk_ids, w13, w2, w13_bias, w2_bias):
        return hidden_states.new_empty(hidden_states.shape[0], w2.shape[1])

    _REGISTERED["moe_router"], _REGISTERED["moe_experts"] = router, experts
    return router, experts


def attention(
    q: Any,
    k: Any,
    v: Any,
    k_cache: Any,
    v_cache: Any,
    *,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    v_head_dim: int,
    attention_kind: str,
    window_size: int = -1,
    q_rope: Any = None,
    k_rope: Any = None,
) -> Any:
    """Call the attention stub; inputs are flattened to ``[tokens, -1]`` here."""
    if attention_kind not in ATTENTION_KINDS:
        raise ValueError(f"attention_kind must be one of {ATTENTION_KINDS}, got {attention_kind!r}")
    op = register()
    tokens = q.shape[0]

    def flat(t: Any) -> Any:
        return None if t is None else t.reshape(tokens, -1)

    return op(
        flat(q),
        flat(k),
        flat(v),
        k_cache,
        v_cache,
        flat(q_rope),
        flat(k_rope),
        int(num_q_heads),
        int(num_kv_heads),
        int(head_dim),
        int(v_head_dim),
        attention_kind,
        int(window_size),
    )


def moe_router(router_logits: Any, *, top_k: int, correction_bias: Any = None) -> tuple[Any, Any]:
    """Call the router stub: ``(topk_weights, topk_ids)`` of shape ``[tokens, top_k]``."""
    if int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k!r}")
    router, _ = register_moe()
    return router(router_logits.reshape(-1, router_logits.shape[-1]), correction_bias, int(top_k))


def moe_experts(
    hidden_states: Any,
    topk_weights: Any,
    topk_ids: Any,
    w13: Any,
    w2: Any,
    *,
    w13_bias: Any = None,
    w2_bias: Any = None,
) -> Any:
    """Call the experts stub over stacked ``[experts, out, in]`` weights; returns ``[tokens, w2 out]``."""
    if len(w13.shape) != 3 or len(w2.shape) != 3:
        raise ValueError("moe_experts expects stacked [experts, out, in] w13 / w2 weights")
    _, experts = register_moe()
    return experts(hidden_states.reshape(-1, hidden_states.shape[-1]), topk_weights, topk_ids, w13, w2,
                   w13_bias, w2_bias)


def classify_attention(num_q_heads: int, num_kv_heads: int, head_dim: int, v_head_dim: int) -> str:
    """Attention kind from head geometry (MLA: one shared latent head, V a prefix of K)."""
    if num_kv_heads == 1 and v_head_dim < head_dim and num_q_heads > 1:
        return "mla"
    if num_kv_heads == num_q_heads:
        return "mha"
    if num_kv_heads == 1:
        return "mqa"
    return "gqa"


__all__ = [
    "ATTENTION_KINDS",
    "ATTENTION_OP",
    "MOE_EXPERTS_OP",
    "MOE_ROUTER_OP",
    "NAMESPACE",
    "attention",
    "classify_attention",
    "moe_experts",
    "moe_router",
    "register",
    "register_moe",
]
