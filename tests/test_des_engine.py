"""M4-02 DES engine acceptance: conservation (2), determinism (3), limits vs L1
(4), monotonicity (5) and the closed-loop 1-client exact identity (1)."""

from __future__ import annotations

import copy
import json
import unittest

from des_support import (
    DES_WORKLOAD,
    GRAPH,
    HETERO,
    PD_HETERO,
    Coeffs,
    SyntheticOracle,
    colo_config,
    load,
    pd_config,
)
from roofsim.des import (
    GatewayParams,
    MemoOracle,
    RequestSpec,
    Simulator,
    TokenizerParams,
    build_from_documents,
    run_point,
    run_sweep,
)
from roofsim.des.events import EventLoop
from roofsim.des.metrics import run_metrics
from roofsim.engine.dag_scheduler import L1StepCostOracle
from roofsim.engine.des_interface import BatchStepState
from roofsim.hardware.topology import ClusterTopology
from roofsim.ir.simgraph import SimGraph

REL = 1e-9
STAMPS = ("arrival", "gateway_start", "gateway_done", "tokenize_start", "tokenized",
          "prefill_start", "prefill_end", "kv_done", "first_token", "last_token")


def _close(a: float, b: float, rel: float = REL) -> bool:
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-300)


class RecordingLoop(EventLoop):
    def __init__(self) -> None:
        super().__init__()
        self.times: list[float] = []

    def run(self, until=None):  # noqa: D401 - same contract, records firing times
        import heapq

        while self._heap and (until is None or self._heap[0][0] <= until):
            t, _, cb, args = heapq.heappop(self._heap)
            self.now = t
            self.n_events += 1
            self.times.append(t)
            cb(*args)
        if until is not None and until > self.now:
            self.now = until


def _l1_parts():
    topo = ClusterTopology.load(HETERO)
    dep = load(PD_HETERO)
    graph = SimGraph.load(GRAPH)
    return graph, topo, dep, load(DES_WORKLOAD)


def _synthetic_pd(**kw):
    return SyntheticOracle(
        prefill=Coeffs(fixed=0.5, per_token=2e-4, per_ctx=1e-5),
        decode=Coeffs(fixed=2.0, per_seq=0.05, per_ctx=1e-5),
        kv_fixed=0.05, kv_per_ctx=1e-4, **kw,
    )


# --------------------------------------------------------------------------- #
class TestConservation(unittest.TestCase):
    CASES = {
        "pd_serial_chunked": dict(cfg=lambda: pd_config(p_workers=2, d_workers=2, chunk=1500, d_cap=6,
                                                       gateway=GatewayParams(500.0, 1e-3),
                                                       tokenizer=TokenizerParams(2, 1e6)),
                                  oracle=_synthetic_pd),
        "pd_async": dict(cfg=lambda: pd_config(p_workers=1, d_workers=3, d_cap=4, async_kv=True),
                         oracle=lambda: _synthetic_pd(kv_overlapped=True)),
        "colocated_mixed": dict(cfg=lambda: colo_config(workers=2, chunk=700, cap=5,
                                                        tokenizer=TokenizerParams(1, 2e6)),
                                oracle=_synthetic_pd),
    }

    def _run(self, name, *, horizon):
        case = self.CASES[name]
        spec = RequestSpec(context_len=2000, output_len=40, prefix_hit_rate=0.3,
                           distribution="uniform", jitter=0.5)
        sim = Simulator(case["cfg"](), MemoOracle(case["oracle"]()), spec, seed=3, record_trace=True)
        sim.loop = RecordingLoop()
        if horizon:
            sim.run_open_loop(400.0, duration=0.5)
        else:
            sim.run_closed_loop(16, max_requests=150)
        return sim

    def test_invariants(self):
        for name in self.CASES:
            for horizon in (False, True):
                with self.subTest(case=name, horizon=horizon):
                    sim = self._run(name, horizon=horizon)
                    m = run_metrics(sim)
                    reqs = sim.requests
                    done = [r for r in reqs if r.last_token is not None]
                    # every arrival completes or is reported in flight at the horizon
                    self.assertEqual(m["requests"]["arrived"], len(reqs))
                    self.assertEqual(m["requests"]["completed"] + m["requests"]["in_flight"], len(reqs))
                    if horizon:
                        self.assertGreater(m["requests"]["in_flight"], 0)
                        self.assertTrue(all(r.arrival <= 0.5 for r in reqs))
                    else:
                        self.assertEqual(m["requests"]["in_flight"], 0)
                        self.assertEqual(sim.tokens_generated, sum(r.output_len for r in reqs))
                    # tokens out == sum(output_len) of completed + partial in-flight output
                    self.assertTrue(m["tokens"]["conserved"], m["tokens"])
                    self.assertEqual(m["tokens"]["completed_output"], sum(r.output_len for r in done))
                    # event times non-decreasing
                    t = sim.loop.times
                    self.assertTrue(all(a <= b for a, b in zip(t, t[1:], strict=False)))
                    # per-request lifecycle ordering
                    for r in done:
                        stamps = [getattr(r, s) for s in STAMPS]
                        self.assertTrue(all(a <= b for a, b in zip(stamps, stamps[1:], strict=False)), r)
                        if r.decode_start is not None:
                            self.assertLessEqual(r.first_token, r.decode_start)
                            self.assertLessEqual(r.decode_start, r.last_token)
                    # no worker / server runs two steps at once; batch <= max_running_requests
                    lanes: dict[str, list[tuple[float, float]]] = {}
                    for track, _name, start, dur, args in sim.tracer.spans:
                        lanes.setdefault(track, []).append((start, dur))
                        cap = (sim.config.decode if track.startswith("decode") else sim.config.prefill)
                        if "batch" in args and cap and cap.max_running_requests:
                            self.assertLessEqual(args["batch"], cap.max_running_requests)
                    for track, spans in lanes.items():
                        spans.sort()
                        for (s0, d0), (s1, _) in zip(spans, spans[1:], strict=False):
                            self.assertLessEqual(s0 + d0, s1 + 1e-12, track)
                    for stage in ("decode", "pool"):
                        if stage in m["stages"]:
                            cap = (sim.config.decode or sim.config.prefill).max_running_requests
                            self.assertLessEqual(m["stages"][stage]["max_batch"], cap)
                    self.assertEqual(sim.tracer.dropped, 0)

    def test_chunked_prefill_splits_long_prompts(self):
        syn = SyntheticOracle(prefill=Coeffs(per_token=1e-3))
        cfg = pd_config(chunk=512)
        sim = Simulator(cfg, MemoOracle(syn, None), RequestSpec(context_len=2000, output_len=1), record_trace=True)
        sim.run_closed_loop(1, max_requests=1)
        steps = [a for tr, _, _, _, a in sim.tracer.spans if tr == "prefill[0]"]
        self.assertEqual([s["new_tokens"] for s in steps], [512, 512, 512, 464])
        r = sim.requests[0]
        self.assertAlmostEqual(r.prefill_end - r.prefill_start, 2.0e-3, places=12)


# --------------------------------------------------------------------------- #
class TestClosedLoopOneClient(unittest.TestCase):
    def test_e2e_equals_deterministic_sum_of_stage_times(self):
        syn = _synthetic_pd()
        gw = GatewayParams(max_rps=1000.0, base_latency_s=2e-3)
        tok = TokenizerParams(cores=4, tokens_per_core_sec=5e5)
        ctx, out, hit = 3000, 20, 0.4
        for async_kv in (False, True):
            with self.subTest(layerwise_async=async_kv):
                syn = _synthetic_pd(kv_overlapped=async_kv)
                cfg = pd_config(gateway=gw, tokenizer=tok, async_kv=async_kv)
                spec = RequestSpec(context_len=ctx, output_len=out, prefix_hit_rate=hit)
                run = run_point(cfg, MemoOracle(syn, None), spec, concurrency=1, requests=5, keep_simulator=True)
                cached = int(hit * ctx)
                pre = syn.estimate_step("prefill", BatchStepState("prefill", ctx - cached, ctx, 1, cached))
                kv = pre.op_results[0].t_total_ms
                prefill_ms = pre.total_step_ms if async_kv else pre.total_step_ms - kv
                kv_ms = 0.0 if async_kv else kv
                dec = [syn.estimate_step("decode", BatchStepState("decode", 1, ctx + 1 + i, 1)).total_step_ms
                       for i in range(out - 1)]
                ttft = 1e-3 + 2e-3 + ctx / 5e5 + (prefill_ms + kv_ms) / 1e3
                e2e = ttft + sum(dec) / 1e3
                for r in run.simulator.requests:
                    self.assertTrue(_close(r.first_token - r.arrival, ttft, 1e-12))
                    self.assertTrue(_close(r.last_token - r.arrival, e2e, 1e-12))
                    self.assertTrue(_close(r.prefill_end - r.prefill_start, prefill_ms / 1e3, 1e-12))
                # back-to-back: each request arrives exactly when the previous completes
                rs = run.simulator.requests
                for a, b in zip(rs, rs[1:], strict=False):
                    self.assertEqual(b.arrival, a.last_token)


# --------------------------------------------------------------------------- #
class TestLimitsVsL1(unittest.TestCase):
    def test_concurrency_one_matches_l1_steps(self):
        graph, topo, dep0, wl = _l1_parts()
        for async_kv in (True, False):
            with self.subTest(layerwise_async=async_kv):
                dep = copy.deepcopy(dep0)
                dep["kv_cache"]["pd_transfer"]["layerwise_async"] = async_kv
                cfg, oracle, spec = build_from_documents(graph, topo, dep, wl, bucket_bits=None)
                run = run_point(cfg, oracle, spec, concurrency=1, requests=3, keep_simulator=True)
                l1 = L1StepCostOracle(graph, topo, dep)
                ctx = spec.context_len
                cached = int(spec.prefix_hit_rate * ctx)
                pre = l1.estimate_step("prefill", BatchStepState("prefill", ctx - cached, ctx, 1, cached))
                kv_ms = sum(o.t_total_ms for o in pre.op_results if o.op_type == "kv_transfer")
                self.assertGreater(kv_ms, 0.0)
                gw = cfg.gateway.service_s + cfg.gateway.base_latency_s
                tok = cfg.tokenizer.service_s(ctx)
                # TTFT = gateway + tokenizer + L1 prefill step; the serial KV transfer is
                # split out of the step and re-added on the KV channel (same total).
                ttft = gw + tok + pre.total_step_ms / 1e3
                dec = [l1.estimate_step("decode", BatchStepState("decode", 1, ctx + 1 + i, 1)).total_step_ms
                       for i in range(spec.output_len - 1)]
                tpot = sum(dec) / len(dec) / 1e3
                m = run.point["metrics"]
                for r in run.simulator.requests:
                    self.assertTrue(_close(r.first_token - r.arrival, ttft), (r.first_token - r.arrival, ttft))
                    if not async_kv:
                        self.assertTrue(_close(r.kv_done - r.kv_start, kv_ms / 1e3))
                        self.assertTrue(_close(r.prefill_end - r.prefill_start, (pre.total_step_ms - kv_ms) / 1e3))
                self.assertTrue(_close(m["ttft_s"]["p50"], ttft))
                self.assertTrue(_close(m["tpot_s"]["p50"], tpot))
                # the decode step barely depends on context here: TPOT ~ step(B=1)
                self.assertTrue(_close(tpot, dec[0] / 1e3, 1e-2))

    def test_saturated_decode_throughput(self):
        step = Coeffs(fixed=5.0, per_seq=0.1)  # decode ms = 5 + 0.1 B
        syn = SyntheticOracle(prefill=Coeffs(fixed=0.01), decode=step)
        for cap, workers in ((16, 1), (32, 2)):
            with self.subTest(max_batch=cap, workers=workers):
                cfg = pd_config(d_workers=workers, d_cap=cap)
                spec = RequestSpec(context_len=100, output_len=200)
                conc = 4 * cap * workers
                run = run_point(cfg, MemoOracle(syn), spec, concurrency=conc, duration=120.0,
                                warmup=conc, include_requests=False)
                d = run.point["metrics"]["stages"]["decode"]
                expect = workers * cap / ((5.0 + 0.1 * cap) / 1e3)
                self.assertEqual(d["max_batch"], cap)
                self.assertTrue(_close(d["decode_tokens_per_s"], expect, 1e-3), (d["decode_tokens_per_s"], expect))
                # completion-based rate: synchronised cohorts make it lumpy (+-1 cohort)
                thr = run.point["metrics"]["throughput"]["output_tokens_per_s"]
                self.assertTrue(_close(thr, expect * 200 / 199, 0.02), (thr, expect))


# --------------------------------------------------------------------------- #
class TestMonotonicity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parts = _l1_parts()

    def _sweep(self, *, dep=None, topo=None, hit=None, concurrency=None, rates=None, requests=600):
        graph, topo0, dep0, wl = self.parts
        wl = copy.deepcopy(wl)
        if hit is not None:
            wl["scenarios"][0]["prefix_hit_rate"] = hit
        cfg, oracle, spec = build_from_documents(graph, topo or topo0, dep or dep0, wl)
        doc, _ = run_sweep(cfg, oracle, spec, concurrencies=concurrency, rates=rates, requests=requests,
                           warmup=50, include_requests=False)
        return [r["metrics"] for r in doc["runs"]]

    def test_concurrency_sweep(self):
        conc = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
        ms = self._sweep(concurrency=conc)
        for key in ("ttft_s", "tpot_s"):
            vals = [m[key]["p50"] for m in ms]
            for a, b in zip(vals, vals[1:], strict=False):
                self.assertLessEqual(a, b * (1 + 1e-9), (key, vals))
        thr = [m["throughput"]["req_per_s"] for m in ms]
        peak = max(thr)
        sat = next(i for i, x in enumerate(thr) if x >= 0.95 * peak)
        for i in range(sat):  # rising part
            self.assertGreaterEqual(thr[i + 1], thr[i] * (1 - 1e-9), thr)
        for x in thr[sat:]:  # then flat (within 5 %)
            self.assertGreaterEqual(x, 0.95 * peak, thr)
        self.assertLess(sat, len(conc) - 1)  # the sweep actually saturates

    def test_prefix_hit_rate_never_increases_ttft(self):
        prev = None
        for hit in (0.0, 0.25, 0.5, 0.9):
            ms = self._sweep(hit=hit, rates=[200.0, 1500.0])
            cur = [[m["ttft_s"][s] for s in ("avg", "p50", "p90", "p99")] for m in ms]
            if prev is not None:
                for p_row, c_row in zip(prev, cur, strict=True):
                    for p, c in zip(p_row, c_row, strict=True):
                        self.assertLessEqual(c, p * (1 + 1e-9), (hit, prev, cur))
            prev = cur

    def _fast_topology(self):
        fast = copy.deepcopy(self.parts[1])
        for prof in fast.chip_profiles.values():
            prof["compute_pflops"] = {k: v * 2 for k, v in prof["compute_pflops"].items()}
            prof["hbm"]["bandwidth_tbps"] *= 2
        return fast

    def test_faster_chip_never_worsens_any_percentile(self):
        """Open loop (fixed arrival process) and GPU-bound closed loop."""
        fast = self._fast_topology()
        for kw in ({"rates": [300.0, 1200.0, 1900.0]}, {"concurrency": [1, 8, 32]}):
            base, quick = self._sweep(**kw), self._sweep(topo=fast, **kw)
            for b, q in zip(base, quick, strict=True):
                for key in ("ttft_s", "tpot_s", "e2e_s"):
                    for s in ("avg", "p50", "p90", "p99"):
                        with self.subTest(sweep=kw, metric=key, stat=s):
                            self.assertLessEqual(q[key][s], b[key][s] * (1 + 1e-9))

    def test_closed_loop_gateway_bound_counter_example(self):
        """Documented limit of the monotonicity property (docs/DES.md): with a
        closed loop bottlenecked on the gateway (max_rps = 2000), Little's law
        pins e2e = N / X; a faster GPU only moves waiting into the gateway queue,
        so TTFT rises while throughput stays at the gateway cap."""
        fast = self._fast_topology()
        kw = {"concurrency": [512], "requests": 8000}
        (b,), (q,) = self._sweep(**kw), self._sweep(topo=fast, **kw)
        self.assertGreater(b["stages"]["gateway"]["utilization"], 0.97)
        self.assertGreater(q["ttft_s"]["p50"], b["ttft_s"]["p50"])
        self.assertLess(q["tpot_s"]["p50"], b["tpot_s"]["p50"])
        self.assertTrue(_close(q["throughput"]["req_per_s"], b["throughput"]["req_per_s"], 0.02))


# --------------------------------------------------------------------------- #
class TestDeterminism(unittest.TestCase):
    def _doc(self, seed, **kw):
        cfg = pd_config(p_workers=2, d_workers=2, chunk=1024, d_cap=8, tokenizer=TokenizerParams(2, 1e6))
        spec = RequestSpec(context_len=1500, output_len=30, prefix_hit_rate=0.2, distribution="uniform", jitter=0.3)
        doc, _ = run_sweep(cfg, MemoOracle(_synthetic_pd()), spec, seed=seed, requests=120, **kw)
        return doc

    def test_same_seed_identical_different_seed_differs(self):
        for kw in ({"concurrencies": [1, 4, 16]}, {"rates": [50.0, 400.0]}):
            a, b, c = self._doc(7, **kw), self._doc(7, **kw), self._doc(8, **kw)
            self.assertEqual(json.dumps(a), json.dumps(b))
            self.assertNotEqual(json.dumps(a["runs"]), json.dumps(c["runs"]))


# --------------------------------------------------------------------------- #
class TestHorizonUtilization(unittest.TestCase):
    """Busy time / utilisation are measured over ``[0, horizon]`` only: a step or
    service still running at ``--duration`` contributes just its in-window part."""

    @staticmethod
    def _staged(duration):
        # gateway 0.1 s -> tokenizer 0.1 s -> prefill 0.1 s -> decode steps of 1 s each.
        cfg = pd_config(gateway=GatewayParams(10.0, 0.0), tokenizer=TokenizerParams(1, 1000.0))
        syn = SyntheticOracle(prefill=Coeffs(per_token=1.0), decode=Coeffs(fixed=1000.0))
        sim = Simulator(cfg, MemoOracle(syn, None), RequestSpec(context_len=100, output_len=3))
        sim.run_closed_loop(1, max_requests=1, duration=duration)
        return sim, run_metrics(sim)

    def test_exact_truncated_busy_time(self):
        # horizon -> expected in-window busy seconds per stage
        cases = {
            0.05: dict(gateway=0.05, tokenizer=0.0, prefill=0.0, decode=0.0),
            0.15: dict(gateway=0.1, tokenizer=0.05, prefill=0.0, decode=0.0),
            0.25: dict(gateway=0.1, tokenizer=0.1, prefill=0.05, decode=0.0),   # inside the prefill step
            0.8: dict(gateway=0.1, tokenizer=0.1, prefill=0.1, decode=0.5),     # inside a decode step
            1.75: dict(gateway=0.1, tokenizer=0.1, prefill=0.1, decode=1.45),   # inside the 2nd decode step
        }
        for h, exp in cases.items():
            with self.subTest(horizon=h):
                sim, m = self._staged(h)
                self.assertEqual(m["horizon_s"], h)
                st = m["stages"]
                got = dict(gateway=st["gateway"]["busy_s"], tokenizer=st["tokenizer"]["busy_s"],
                           prefill=st["prefill"]["per_worker"][0]["busy_s"],
                           decode=st["decode"]["per_worker"][0]["busy_s"])
                for k, v in exp.items():
                    self.assertAlmostEqual(got[k], v, places=12, msg=k)
                    self.assertAlmostEqual(st[k]["utilization"], v / h, places=12, msg=k)
                    self.assertGreaterEqual(st[k]["utilization"], 0.0)
                    self.assertLessEqual(st[k]["utilization"], 1.0)
                self.assertEqual(m["requests"]["completed"] + m["requests"]["in_flight"], 1)
                self.assertTrue(m["tokens"]["conserved"], m["tokens"])

    def test_issue_reproduction(self):
        # Agent D's probe: prefill 1 ms/token in chunks of 1, decode step 10 s, horizon 0.15 s.
        syn = SyntheticOracle(prefill=Coeffs(per_ctx=1.0), decode=Coeffs(per_ctx=1000.0))
        cfg = pd_config(chunk=1, p_cap=1)
        sim = Simulator(cfg, MemoOracle(syn, None), RequestSpec(context_len=10, output_len=2))
        sim.run_closed_loop(1, max_requests=1, duration=0.15)
        m = run_metrics(sim)
        dec = m["stages"]["decode"]
        self.assertLessEqual(dec["utilization"], 1.0)
        self.assertLessEqual(dec["per_worker"][0]["busy_s"], m["horizon_s"])
        self.assertTrue(m["tokens"]["conserved"], m["tokens"])

    def test_matches_trace_clipped_to_horizon(self):
        """Every stage's busy time == sum of its trace spans intersected with [0, horizon]."""
        spec = RequestSpec(context_len=2000, output_len=40, prefix_hit_rate=0.3, distribution="uniform", jitter=0.5)
        for name, case in TestConservation.CASES.items():
            for duration in (0.05, 0.2, 0.5, 1.0):
                with self.subTest(case=name, duration=duration):
                    sim = Simulator(case["cfg"](), MemoOracle(case["oracle"]()), spec, seed=5, record_trace=True)
                    sim.run_open_loop(400.0, duration=duration)
                    m = run_metrics(sim)
                    h = m["horizon_s"]
                    self.assertEqual(sim.tracer.dropped, 0)
                    clipped: dict[str, float] = {}
                    for track, _n, start, dur, _a in sim.tracer.spans:
                        stage = track.split("[")[0]
                        clipped[stage] = clipped.get(stage, 0.0) + max(0.0, min(start + dur, h) - start)
                    st = m["stages"]
                    got = {"gateway": st["gateway"]["busy_s"], "tokenizer": st["tokenizer"]["busy_s"]}
                    if "kv_transfer" in st:
                        got["kv"] = st["kv_transfer"]["busy_s"]
                    for stage in ("prefill", "decode", "pool"):
                        if stage in st:
                            got[stage] = sum(w["busy_s"] for w in st[stage]["per_worker"])
                    for stage, busy in got.items():
                        self.assertAlmostEqual(busy, clipped.get(stage, 0.0), delta=1e-9 * max(1.0, busy), msg=stage)
                    for stage, block in st.items():
                        self.assertGreaterEqual(block["utilization"], 0.0, stage)
                        self.assertLessEqual(block["utilization"], 1.0 + 1e-12, stage)
                        for w in block.get("per_worker", []):
                            self.assertLessEqual(w["utilization"], 1.0 + 1e-12, stage)


if __name__ == "__main__":
    unittest.main()
