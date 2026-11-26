"""DES parameters resolved from the existing RoofSim documents (no new schema fields).

=====================  =====================================================
Stage                  Source
=====================  =====================================================
Gateway                ``cluster_nodes[kind=gateway][0].attributes``:
                       ``max_rps`` (FIFO single server, service ``1/max_rps``)
                       and ``base_latency_ms`` (pure delay).  Absent => 0.
Tokenizer              ``node_profiles[<profile>].cpu`` of the distinct nodes
                       hosting the entry role (prefill role in P-D, the pool
                       role when colocated): ``tokenizer_cores`` summed,
                       ``tokens_per_core_sec`` = slowest node.  Absent => 0 s.
Prefill / pool         ``roles[<role>]``: ``dp`` workers, ``chunk_size``
                       (token budget per step), ``max_running_requests``.
Radix prefix cache     ``kv_cache.p_radix_cache`` (default ``true``).
P->D KV transfer       ``kv_cache.pd_transfer.layerwise_async`` (default
                       ``false``); the time itself comes from the oracle.
Decode                 ``roles[<decode>]``: ``dp`` workers,
                       ``max_running_requests`` (unbounded when absent).
Requests               workload scenario: ``context_len``, ``new_input_len``
                       (tokenized tokens, default ``context_len``),
                       ``output_len`` (default 1), ``prefix_hit_rate``,
                       ``concurrency_list`` and ``slo``.
=====================  =====================================================
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from roofsim.engine.dag_scheduler import resolve_role_placements

SIZE_DISTRIBUTIONS = ("fixed", "uniform", "exponential")


@dataclass(frozen=True)
class GatewayParams:
    max_rps: float | None = None
    base_latency_s: float = 0.0

    @property
    def service_s(self) -> float:
        return 1.0 / self.max_rps if self.max_rps else 0.0


@dataclass(frozen=True)
class TokenizerParams:
    cores: int = 1
    tokens_per_core_sec: float | None = None

    def service_s(self, tokens: int) -> float:
        return tokens / self.tokens_per_core_sec if self.tokens_per_core_sec else 0.0


@dataclass(frozen=True)
class PoolParams:
    role: str
    workers: int = 1
    chunk_size: int | None = None
    max_running_requests: int | None = None


@dataclass(frozen=True)
class DESConfig:
    """Resolved engine parameters.  ``decode`` is ``None`` in colocated mode."""

    mode: str  # "pd_disaggregated" | "colocated"
    gateway: GatewayParams
    tokenizer: TokenizerParams
    prefill: PoolParams
    decode: PoolParams | None
    radix_cache: bool = True
    layerwise_async: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RequestSpec:
    """Nominal request sizes; ``distribution`` draws seeded sizes around them."""

    context_len: int
    new_input_len: int | None = None
    output_len: int = 1
    prefix_hit_rate: float = 0.0
    distribution: str = "fixed"
    jitter: float = 0.0
    slo: dict[str, float] = field(default_factory=dict)
    concurrency_list: tuple[int, ...] = ()
    name: str = ""

    def __post_init__(self) -> None:
        if self.context_len < 1:
            raise ValueError("context_len must be >= 1")
        if self.output_len < 0:
            raise ValueError("output_len must be >= 0")
        if not 0.0 <= self.prefix_hit_rate < 1.0:
            raise ValueError("prefix_hit_rate must be in [0, 1)")
        if self.distribution not in SIZE_DISTRIBUTIONS:
            raise ValueError(f"distribution must be one of {SIZE_DISTRIBUTIONS}")
        if not 0.0 <= self.jitter < 1.0:
            raise ValueError("jitter must be in [0, 1)")

    @classmethod
    def from_scenario(
        cls, scenario: Mapping[str, Any], *, distribution: str = "fixed", jitter: float = 0.0
    ) -> RequestSpec:
        new = scenario.get("new_input_len")
        return cls(
            context_len=int(scenario["context_len"]),
            new_input_len=None if new is None else int(new),
            output_len=int(scenario.get("output_len", 1)),
            prefix_hit_rate=float(scenario.get("prefix_hit_rate", 0.0) or 0.0),
            distribution=distribution,
            jitter=float(jitter),
            slo={str(k): float(v) for k, v in (scenario.get("slo") or {}).items()},
            concurrency_list=tuple(int(c) for c in scenario.get("concurrency_list") or ()),
            name=str(scenario.get("name", "")),
        )

    def _draw(self, rng: random.Random, mean: int, minimum: int) -> int:
        if self.distribution == "fixed" or mean <= 0:
            return mean
        if self.distribution == "uniform":
            lo, hi = mean * (1.0 - self.jitter), mean * (1.0 + self.jitter)
            return max(minimum, int(round(rng.uniform(lo, hi))))
        return max(minimum, int(math.ceil(rng.expovariate(1.0 / mean))))

    def sample(self, rng: random.Random) -> tuple[int, int, int]:
        """``(context_len, tokenize_len, output_len)`` of one request."""
        ctx = self._draw(rng, self.context_len, 1)
        tok_mean = self.context_len if self.new_input_len is None else self.new_input_len
        tok = self._draw(rng, tok_mean, 0)
        out = self.output_len if self.output_len <= 1 else self._draw(rng, self.output_len, 1)
        return ctx, tok, out


def _pd_roles(roles: list[str]) -> tuple[str, str]:
    # Same convention as the sharding pass (P->D KV hand-off insertion).
    src = "prefill" if "prefill" in roles else roles[0]
    dst = "decode" if "decode" in roles else roles[-1]
    return src, dst


def _pool(deployment: Mapping[str, Any], role: str) -> PoolParams:
    cfg = (deployment.get("roles") or {})[role]
    chunk = cfg.get("chunk_size")
    mrr = cfg.get("max_running_requests")
    return PoolParams(
        role=role,
        workers=max(1, int(cfg.get("dp", 1) or 1)),
        chunk_size=None if chunk is None else int(chunk),
        max_running_requests=None if mrr is None else int(mrr),
    )


def _gateway(topology: Any) -> GatewayParams:
    for node in topology.cluster_nodes:
        if node.get("kind") == "gateway":
            attrs = node.get("attributes") or {}
            rps = attrs.get("max_rps")
            return GatewayParams(
                max_rps=float(rps) if rps else None,
                base_latency_s=float(attrs.get("base_latency_ms", 0.0) or 0.0) / 1e3,
            )
    return GatewayParams()


def _tokenizer(topology: Any, deployment: Mapping[str, Any], role: str) -> TokenizerParams:
    placements = resolve_role_placements(topology, deployment).get(role) or []
    seen: dict[str, str] = {}
    for p in placements:
        seen.setdefault(p.node_id, p.node_profile_name)
    cores, rates = 0, []
    for profile_name in seen.values():
        cpu = (topology.node_profiles.get(profile_name) or {}).get("cpu") or {}
        if cpu.get("tokenizer_cores") and cpu.get("tokens_per_core_sec"):
            cores += int(cpu["tokenizer_cores"])
            rates.append(float(cpu["tokens_per_core_sec"]))
    if not rates:
        return TokenizerParams()
    return TokenizerParams(cores=max(1, cores), tokens_per_core_sec=min(rates))


def build_config(topology: Any, deployment: Mapping[str, Any], *, role: str | None = None) -> DESConfig:
    """Resolve :class:`DESConfig` from a cluster topology and a deployment document.

    ``role`` selects the pool role in colocated mode (default: first role).
    """
    roles = list(deployment.get("roles") or {})
    if not roles:
        raise ValueError("deployment has no roles")
    kv = deployment.get("kv_cache") or {}
    pd = kv.get("pd_transfer") or {}
    mode = str(deployment.get("mode", "colocated"))
    if mode == "pd_disaggregated" and len(roles) >= 2:
        p_role, d_role = _pd_roles(roles)
        if p_role == d_role:
            raise ValueError("P-D deployment needs distinct prefill and decode roles")
        prefill, decode = _pool(deployment, p_role), _pool(deployment, d_role)
    else:
        mode = "colocated"
        pool_role = role or roles[0]
        if pool_role not in roles:
            raise ValueError(f"role {pool_role!r} not in deployment roles {roles}")
        prefill, decode = _pool(deployment, pool_role), None
    return DESConfig(
        mode=mode,
        gateway=_gateway(topology),
        tokenizer=_tokenizer(topology, deployment, prefill.role),
        prefill=prefill,
        decode=decode,
        radix_cache=bool(kv.get("p_radix_cache", True)),
        layerwise_async=bool(pd.get("layerwise_async", False)),
    )


__all__ = [
    "SIZE_DISTRIBUTIONS",
    "DESConfig",
    "GatewayParams",
    "PoolParams",
    "RequestSpec",
    "TokenizerParams",
    "build_config",
]
