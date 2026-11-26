"""Shared helpers for the M4-02 DES test suites (not a test module itself)."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "src"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from roofsim.des import (  # noqa: E402
    DESConfig,
    GatewayParams,
    MemoOracle,
    PoolParams,
    RequestSpec,
    TokenizerParams,
    run_point,
)
from roofsim.engine.dag_scheduler import StepSimulationResult  # noqa: E402

GRAPH = ROOT / "configs" / "graphs" / "mini_sparse_moe.simgraph.json"
HETERO = ROOT / "configs" / "hardware" / "cluster_hetero_pd_b300_h200.json"
PD_HETERO = ROOT / "configs" / "deployments" / "pd_hetero_b300_h200.json"
DES_WORKLOAD = ROOT / "configs" / "workloads" / "des_mini_sweep.json"


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Coeffs:
    """``t_ms = fixed + per_seq*B + per_token*B*S_new + per_ctx*B*S_ctx``."""

    fixed: float = 0.0
    per_seq: float = 0.0
    per_token: float = 0.0
    per_ctx: float = 0.0

    def ms(self, s) -> float:
        b = s.batch_size
        return self.fixed + self.per_seq * b + self.per_token * b * s.active_tokens + self.per_ctx * b * s.context_tokens


class SyntheticOracle:
    """Analytic :class:`StepCostOracle` used by the DES tests.

    ``prefill`` costs ``prefill`` / ``mixed`` steps, ``decode`` the decode steps.
    Prefill steps carry a ``kv_transfer`` op of ``kv_fixed + kv_per_ctx*B*S_ctx``
    ms; it is added to the step (serial) or overlapped (``max``) when
    ``kv_overlapped``.  ``speed`` divides every time (a "faster chip").
    """

    def __init__(self, prefill: Coeffs = Coeffs(), decode: Coeffs = Coeffs(), *, kv_fixed: float = 0.0,
                 kv_per_ctx: float = 0.0, kv_overlapped: bool = False, speed: float = 1.0) -> None:
        self.prefill, self.decode = prefill, decode
        self.kv_fixed, self.kv_per_ctx = kv_fixed, kv_per_ctx
        self.kv_overlapped, self.speed = kv_overlapped, speed
        self.calls = 0

    def estimate_step(self, role: str, state) -> StepSimulationResult:
        self.calls += 1
        dec = state.phase == "decode"
        t = (self.decode if dec else self.prefill).ms(state) / self.speed
        ops = []
        total = t
        if not dec and (self.kv_fixed or self.kv_per_ctx):
            kv = (self.kv_fixed + self.kv_per_ctx * state.batch_size * state.context_tokens) / self.speed
            ops.append(SimpleNamespace(op_type="kv_transfer", t_total_ms=kv))
            total = max(t, kv) if self.kv_overlapped else t + kv
        return StepSimulationResult(
            scenario_name=f"synthetic:{role}", phase=state.phase, total_step_ms=total,
            compute_bound_ms=t, hbm_bound_ms=0.0, comm_bound_ms=total - t, launch_bound_ms=0.0,
            dominant_bottleneck="compute", hbm_peak_gb=0.0, hbm_capacity_gb=0.0, oom=False,
            op_results=ops, role=role,
        )


def pd_config(*, p_workers=1, d_workers=1, chunk=None, p_cap=None, d_cap=None, gateway=None,
              tokenizer=None, async_kv=False, radix=True) -> DESConfig:
    return DESConfig(
        mode="pd_disaggregated",
        gateway=gateway or GatewayParams(),
        tokenizer=tokenizer or TokenizerParams(),
        prefill=PoolParams("prefill", p_workers, chunk, p_cap),
        decode=PoolParams("decode", d_workers, None, d_cap),
        radix_cache=radix,
        layerwise_async=async_kv,
    )


def colo_config(*, workers=1, chunk=None, cap=None, gateway=None, tokenizer=None) -> DESConfig:
    return DESConfig(
        mode="colocated",
        gateway=gateway or GatewayParams(),
        tokenizer=tokenizer or TokenizerParams(),
        prefill=PoolParams("worker", workers, chunk, cap),
        decode=None,
    )


# --------------------------------------------------------------------------- #
# Queueing-theory replications (module-level so they pickle for processes)    #
# --------------------------------------------------------------------------- #
MU = 1000.0  # service rate of one server (1/s); mean service = 1 ms


def queue_replication(kind: str, rho: float, n: int, seed: int, servers: int = 1) -> tuple[float, int]:
    """One seeded replication; returns ``(sum of waits, count)`` after a 1 % warm-up.

    * ``md1`` / ``mm1``: Poisson arrivals into one prefill worker with batch cap
      1; the synthetic step time is ``1 µs * tokens`` with fixed (M/D/1) or
      exponential (M/M/1) prompt sizes of mean 1000 tokens => mean 1 ms.
      Wait = ``prefill_start - tokenized``.
    * ``mmc``: the tokenizer stage with ``servers`` cores, exponential sizes,
      ``tokens_per_core_sec = 1e6``.  Wait = ``tokenize_start - gateway_done``.
    """
    if kind in ("md1", "mm1"):
        cfg = colo_config(cap=1)
        oracle = SyntheticOracle(prefill=Coeffs(per_token=1e-3))
        spec = RequestSpec(context_len=1000, output_len=1,
                           distribution="exponential" if kind == "mm1" else "fixed")
        lam = rho * MU
    else:
        cfg = colo_config(tokenizer=TokenizerParams(cores=servers, tokens_per_core_sec=1e6))
        oracle = SyntheticOracle()
        spec = RequestSpec(context_len=1000, output_len=1, distribution="exponential")
        lam = rho * MU * servers
    run = run_point(cfg, MemoOracle(oracle, None), spec, rate=lam, requests=n, seed=seed,
                    include_requests=False, keep_simulator=True)
    reqs = run.simulator.requests[n // 100:]
    if kind == "mmc":
        waits = [r.tokenize_start - r.gateway_done for r in reqs]
    else:
        waits = [r.prefill_start - r.tokenized for r in reqs]
    return sum(waits), len(waits)
