"""Memoised, bucketed access to a :class:`~roofsim.engine.des_interface.StepCostOracle`.

Bucketing
---------
Every token / batch count ``n`` passed to the oracle is rounded **up** onto a
geometric grid with ``2**bits`` points per octave::

    step(n) = 2 ** max(0, n.bit_length() - 1 - bits)
    q(n)    = ceil(n / step(n)) * step(n)

so ``n <= q(n) < n * (1 + 2**-bits)``: values below ``2**(bits + 1)`` are
exact, and powers of two (and every multiple of ``step(n)``) are fixed points.
Error bound: the bucketed counts are ``batch_size``, ``active_tokens`` and
``context_tokens`` (``prefix_hit_tokens`` too, though the L1 oracle ignores
it).  For any step-time function that is non-decreasing and at most linear in
each count separately (``t(.., a*n, ..) <= a*t(.., n, ..)`` for ``a >= 1`` —
true for every roofline term: fixed weight traffic, per-token work, attention
``~ B * S_new * S_ctx``) the bucketed latency is conservative and its relative
error is at most ``(1 + 2**-bits)**d - 1`` where ``d`` is the number of rounded
counts: ``d = 3`` for prefill / mixed steps (< 4.8 % at the default
``bits=6``), ``d = 2`` for decode steps whose ``active_tokens = 1`` is exact
(< 3.2 %).  ``bits=None`` disables bucketing (every distinct state is costed
exactly).  ``tests/test_des_core.py`` checks the bound against un-bucketed
:class:`~roofsim.engine.dag_scheduler.L1StepCostOracle` calls.  ``tests/test_des_oracle.py`` checks the bound against un-bucketed
:class:`~roofsim.engine.dag_scheduler.L1StepCostOracle` calls.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from roofsim.engine.des_interface import BatchStepState

DEFAULT_BUCKET_BITS = 6


def error_bound(bits: int | None, rounded_counts: int = 3) -> float:
    """Worst-case relative over-estimate of a bucketed step (see module docstring)."""
    return 0.0 if bits is None else (1.0 + 2.0**-bits) ** rounded_counts - 1.0


def quantize(n: int, bits: int | None = DEFAULT_BUCKET_BITS) -> int:
    """Round ``n`` up onto the geometric grid (identity when ``bits`` is ``None``)."""
    n = int(n)
    if bits is None or n <= 0:
        return n
    step = 1 << max(0, n.bit_length() - 1 - int(bits))
    return -(-n // step) * step


@dataclass(frozen=True)
class StepCost:
    """Oracle answer in seconds; ``kv_seconds`` is the share billed to ``kv_transfer`` ops."""

    seconds: float
    kv_seconds: float
    oom: bool


class MemoOracle:
    """Caches ``oracle.estimate_step`` by bucketed state; counts calls and hits."""

    def __init__(self, oracle: Any, bucket_bits: int | None = DEFAULT_BUCKET_BITS) -> None:
        if bucket_bits is not None and int(bucket_bits) < 0:
            raise ValueError("bucket_bits must be >= 0 or None")
        self.oracle = oracle
        self.bucket_bits = bucket_bits
        self._cache: dict[tuple[Any, ...], StepCost] = {}
        self.calls = 0
        self.hits = 0

    @property
    def unique_states(self) -> int:
        return len(self._cache)

    def step(
        self,
        role: str,
        phase: str,
        batch_size: int,
        active_tokens: int,
        context_tokens: int,
        prefix_hit_tokens: int = 0,
    ) -> StepCost:
        bits = self.bucket_bits
        key = (
            role,
            phase,
            quantize(batch_size, bits),
            quantize(active_tokens, bits),
            quantize(context_tokens, bits),
            quantize(prefix_hit_tokens, bits),
        )
        self.calls += 1
        hit = self._cache.get(key)
        if hit is not None:
            self.hits += 1
            return hit
        state = BatchStepState(
            phase=phase,
            active_tokens=key[3],
            context_tokens=key[4],
            batch_size=key[2],
            prefix_hit_tokens=key[5],
        )
        res = self.oracle.estimate_step(role, state)
        kv_ms = sum(
            float(getattr(o, "t_total_ms", 0.0))
            for o in (getattr(res, "op_results", None) or [])
            if getattr(o, "op_type", "") == "kv_transfer"
        )
        total_ms = float(res.total_step_ms)
        if not total_ms >= 0.0:
            raise ValueError(f"oracle returned an invalid step time {total_ms!r} for {role}:{phase}")
        cost = StepCost(total_ms / 1e3, min(kv_ms, total_ms) / 1e3, bool(getattr(res, "oom", False)))
        self._cache[key] = cost
        return cost

    def stats(self) -> dict[str, Any]:
        return {
            "bucket_bits": self.bucket_bits,
            "calls": self.calls,
            "hits": self.hits,
            "unique_states": self.unique_states,
        }


__all__ = ["DEFAULT_BUCKET_BITS", "MemoOracle", "StepCost", "error_bound", "quantize"]
