"""M4-02 acceptance 1 — the DES against closed-form queueing theory (synthetic oracle).

Mean waiting times of long seeded runs are compared with the closed forms
(M/D/1 and M/M/1 at a prefill worker with batch cap 1; M/M/c at the
tokenizer stage) at ρ ∈ {0.3, 0.7, 0.9} with a **3 %** tolerance.

Why the run lengths justify 3 %: every case is split into ``R = 8``
independent replications (seeds 1..8, first 1 % of each discarded as warm-up);
the standard error ``se`` of the pooled mean is estimated from the spread of the
replication means.  Run lengths are sized from the asymptotic variance of the
mean wait (which grows like ``(1 - ρ)^-4``) so that ``se <= 1.2 %`` of the
closed form, i.e. 3 % is at least 2.5 standard errors; the test asserts that
bound too, so a too-short run fails loudly instead of passing by luck.

Exponential prompt sizes are ``ceil(Exp(mean=1000))`` tokens (1 µs/token):
the discretisation shifts the mean service time by +0.05 % and the M/M/1
mean wait by < 0.2 %, well inside the tolerance.

The replications run in a process pool (pure functions of their seed), so the
suite stays fast on multi-core hosts (~1.9e6 requests per seed x 8 seeds,
~100 CPU-seconds in total).
"""

from __future__ import annotations

import math
import multiprocessing
import os
import unittest
from concurrent.futures import ProcessPoolExecutor

from des_support import MU, queue_replication

REPLICATIONS = 8
TOLERANCE = 0.03
MAX_REL_SE = 0.012
MMC_SERVERS = 2

#: (kind, rho) -> requests per replication
RUN_LENGTH = {
    ("md1", 0.3): 30_000, ("md1", 0.7): 80_000, ("md1", 0.9): 250_000,
    ("mm1", 0.3): 40_000, ("mm1", 0.7): 90_000, ("mm1", 0.9): 550_000,
    ("mmc", 0.3): 120_000, ("mmc", 0.7): 180_000, ("mmc", 0.9): 600_000,
}


def closed_form(kind: str, rho: float, c: int = MMC_SERVERS) -> float:
    """Mean waiting time in queue (seconds) with service rate ``MU`` per server."""
    if kind == "md1":
        return rho / (2 * MU * (1 - rho))
    if kind == "mm1":
        return rho / (MU * (1 - rho))
    a = rho * c  # offered load in Erlangs
    head = sum(a**k / math.factorial(k) for k in range(c))
    tail = a**c / math.factorial(c) / (1 - rho)
    p_wait = tail / (head + tail)  # Erlang C
    return p_wait / (c * MU * (1 - rho))


_RESULTS: dict[tuple[str, float], tuple[float, float]] = {}


def setUpModule() -> None:
    jobs = [(k, rho, n, seed, MMC_SERVERS if k == "mmc" else 1)
            for (k, rho), n in RUN_LENGTH.items() for seed in range(1, REPLICATIONS + 1)]
    workers = max(1, min(len(jobs), (os.cpu_count() or 1), 32))
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        out = list(pool.map(queue_replication, *zip(*jobs, strict=True)))
    for (k, rho), _n in RUN_LENGTH.items():
        reps = [(s, c) for (kk, rr, *_), (s, c) in zip(jobs, out, strict=True) if (kk, rr) == (k, rho)]
        means = [s / c for s, c in reps]
        pooled = sum(s for s, _ in reps) / sum(c for _, c in reps)
        m = sum(means) / len(means)
        se = math.sqrt(sum((x - m) ** 2 for x in means) / (len(means) - 1) / len(means))
        _RESULTS[(k, rho)] = (pooled, se)


class TestClosedForms(unittest.TestCase):
    def _check(self, kind: str) -> None:
        for rho in (0.3, 0.7, 0.9):
            with self.subTest(kind=kind, rho=rho):
                mean, se = _RESULTS[(kind, rho)]
                ref = closed_form(kind, rho)
                err = (mean - ref) / ref
                msg = f"{kind} rho={rho}: sim {mean:.6g}s vs {ref:.6g}s ({err:+.2%}, se {se / ref:.2%})"
                self.assertLessEqual(se / ref, MAX_REL_SE, "run too short for the tolerance: " + msg)
                self.assertLessEqual(abs(err), TOLERANCE, msg)

    def test_md1_prefill_worker(self) -> None:
        self._check("md1")

    def test_mm1_prefill_worker(self) -> None:
        self._check("mm1")

    def test_mmc_tokenizer(self) -> None:
        self._check("mmc")

    def test_closed_forms_sanity(self) -> None:
        # Erlang C with c = 1 reduces to M/M/1; M/D/1 waits half of M/M/1.
        for rho in (0.3, 0.7, 0.9):
            self.assertAlmostEqual(closed_form("mmc", rho, 1), closed_form("mm1", rho), places=15)
            self.assertAlmostEqual(2 * closed_form("md1", rho), closed_form("mm1", rho), places=15)


if __name__ == "__main__":
    unittest.main()
