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

The op is mapped by the built-in ``roofsim`` rule set
(:mod:`roofsim.frontends._builtin_rules`) to a canonical ``attention`` node.
It is never executed for real: calling it outside a fake / meta trace raises.

Importing this module does not import PyTorch; call :func:`register` first.
"""

from __future__ import annotations

from typing import Any

NAMESPACE = "roofsim_capture"
ATTENTION_OP = f"{NAMESPACE}::attention"
ATTENTION_KINDS = ("mha", "gqa", "mqa", "mla", "sparse")

#: Explicit schema (this module uses postponed annotations, so it cannot be inferred).
ATTENTION_SCHEMA = (
    "(Tensor q, Tensor? k, Tensor? v, Tensor k_cache, Tensor? v_cache, Tensor? q_rope, "
    "Tensor? k_rope, int num_q_heads, int num_kv_heads, int head_dim, int v_head_dim, "
    "str attention_kind, int window_size) -> Tensor"
)

_REGISTERED: dict[str, Any] = {}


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
    "NAMESPACE",
    "attention",
    "classify_attention",
    "register",
]
