"""M4-02 DES building blocks: event heap, oracle memoisation / bucketing,
statistics, SLO evaluation, inflection and document-driven configuration."""

from __future__ import annotations

import copy
import random
import unittest

from des_support import GRAPH, HETERO, PD_HETERO, Coeffs, SyntheticOracle, load
from roofsim.des import (
    DESConfig,
    EventLoop,
    MemoOracle,
    RequestSpec,
    build_config,
    evaluate_slo,
    inflection,
    percentile,
    quantize,
    summarize,
)
from roofsim.des.oracle import error_bound
from roofsim.engine.dag_scheduler import L1StepCostOracle
from roofsim.engine.des_interface import BatchStepState
from roofsim.hardware.topology import ClusterTopology
from roofsim.ir.simgraph import SimGraph


class TestEventLoop(unittest.TestCase):
    def test_time_then_fifo_tie_breaking(self):
        loop, seen = EventLoop(), []
        for t, tag in ((2.0, "c"), (1.0, "a"), (2.0, "d"), (1.0, "b")):
            loop.schedule(t, seen.append, tag)
        loop.run()
        self.assertEqual(seen, ["a", "b", "c", "d"])
        self.assertEqual(loop.now, 2.0)
        self.assertEqual(loop.n_events, 4)

    def test_rejects_past_and_honours_until(self):
        loop, seen = EventLoop(), []
        loop.schedule(1.0, seen.append, 1)
        loop.schedule(5.0, seen.append, 5)
        loop.run(until=3.0)
        self.assertEqual(seen, [1])
        self.assertEqual(loop.now, 3.0)
        self.assertEqual(loop.pending(), 1)
        with self.assertRaises(ValueError):
            loop.schedule(2.0, seen.append, 2)
        loop.run()
        self.assertEqual(seen, [1, 5])


class TestQuantize(unittest.TestCase):
    def test_grid_properties(self):
        for bits in (0, 3, 6, 8):
            prev = 0
            for n in list(range(1, 3000)) + [10**5 + 7, 2**20 + 1, 123456789]:
                q = quantize(n, bits)
                self.assertGreaterEqual(q, n)
                self.assertLess(q, n * (1 + 2.0**-bits) + 1e-9)
                self.assertEqual(quantize(q, bits), q)  # idempotent
                if n < 3000:
                    self.assertGreaterEqual(q, prev)  # monotone
                    prev = q
                if n < 2 ** (bits + 1):
                    self.assertEqual(q, n)
        for k in range(30):
            self.assertEqual(quantize(2**k, 6), 2**k)
        self.assertEqual(quantize(1001, None), 1001)
        self.assertEqual(quantize(0, 6), 0)


class TestMemoOracle(unittest.TestCase):
    def test_caches_by_bucket_and_splits_kv(self):
        syn = SyntheticOracle(prefill=Coeffs(fixed=1.0, per_token=0.01), kv_fixed=0.5)
        memo = MemoOracle(syn, bucket_bits=6)
        a = memo.step("p", "prefill", 1, 1000, 1000)
        b = memo.step("p", "prefill", 1, 1000, 1000)
        self.assertIs(a, b)
        self.assertEqual((memo.calls, memo.hits, syn.calls), (2, 1, 1))
        self.assertAlmostEqual(a.seconds, (1.0 + 10.0 + 0.5) / 1e3, places=15)
        self.assertAlmostEqual(a.kv_seconds, 0.5e-3, places=15)
        memo.step("p", "prefill", 1, 1001, 1001)  # buckets onto 1008
        self.assertEqual(syn.calls, 2)
        memo.step("p", "prefill", 1, 1007, 1007)
        self.assertEqual(syn.calls, 2)
        self.assertEqual(memo.stats()["unique_states"], 2)
        exact = MemoOracle(syn, None)
        exact.step("p", "prefill", 1, 1001, 1001)
        exact.step("p", "prefill", 1, 1007, 1007)
        self.assertEqual(exact.unique_states, 2)
        with self.assertRaises(ValueError):
            MemoOracle(syn, -1)

    def test_bucketing_error_bound_against_l1(self):
        """Bucketed L1 latencies are conservative and within the documented bound."""
        topo = ClusterTopology.load(HETERO)
        dep = load(PD_HETERO)
        oracle = L1StepCostOracle(SimGraph.load(GRAPH), topo, dep)
        bits = 6
        memo = MemoOracle(oracle, bits)
        rng = random.Random(7)
        cases = [("prefill", "prefill", b, s, s + c) for b in (1, 3, 130, 255)
                 for s in (129, 1001, 5003) for c in (0, 777)]
        cases += [("decode", "decode", b, 1, c) for b in (1, 17, 129, 200, 255) for c in (131, 2049, 9001)]
        cases += [("decode", "decode", rng.randint(1, 512), 1, rng.randint(1, 20000)) for _ in range(20)]
        worst = 0.0
        for role, phase, b, s, c in cases:
            exact = oracle.estimate_step(role, BatchStepState(phase, s, c, b)).total_step_ms
            got = memo.step(role, phase, b, s, c).seconds * 1e3
            rel = (got - exact) / exact
            worst = max(worst, rel)
            self.assertGreaterEqual(rel, -1e-12, (role, b, s, c))
            self.assertLessEqual(rel, error_bound(bits, 3 if phase == "prefill" else 2), (role, b, s, c))
        self.assertGreater(worst, 0.0)  # the grid actually rounded something
        self.assertAlmostEqual(error_bound(6, 1), 2.0**-6)
        self.assertEqual(error_bound(None), 0.0)


class TestStatistics(unittest.TestCase):
    def test_percentile_linear_interpolation(self):
        v = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(percentile(v, 0), 1.0)
        self.assertEqual(percentile(v, 100), 4.0)
        self.assertAlmostEqual(percentile(v, 50), 2.5)
        self.assertAlmostEqual(percentile(v, 90), 3.7)
        self.assertIsNone(percentile([], 50))
        s = summarize([3.0, 1.0, 2.0])
        self.assertEqual((s["count"], s["avg"], s["p50"], s["max"]), (3, 2.0, 2.0, 3.0))
        self.assertIsNone(summarize([])["avg"])

    def test_slo_and_inflection(self):
        m = {"ttft_s": {"avg": 0.2, "p90": 0.4}, "tpot_s": {"p50": 0.03}, "e2e_s": {"p99": None}}
        ok = evaluate_slo(m, {"ttft_avg_s": 0.25, "tpot_p50_ms": 30.0})
        self.assertTrue(ok["met"])
        bad = evaluate_slo(m, {"ttft_p90_s": 0.3, "tpot_p50_ms": 40.0})
        self.assertFalse(bad["met"])
        self.assertEqual([c["met"] for c in bad["checks"]], [False, True])
        self.assertFalse(evaluate_slo(m, {"e2e_p99_s": 1.0})["met"])  # no samples => not met
        self.assertIsNone(evaluate_slo(m, {}))
        with self.assertRaises(ValueError):
            evaluate_slo(m, {"latency_p90_s": 1.0})
        pts = [(1, {"met": True}), (8, {"met": True}), (32, {"met": False}), (64, {"met": False})]
        self.assertEqual(inflection(pts), 8)
        self.assertIsNone(inflection([(1, {"met": False})]))
        self.assertIsNone(inflection([(1, None)]))


class TestConfig(unittest.TestCase):
    def test_pd_config_from_documents(self):
        topo = ClusterTopology.load(HETERO)
        dep = load(PD_HETERO)
        cfg = build_config(topo, dep)
        self.assertIsInstance(cfg, DESConfig)
        self.assertEqual(cfg.mode, "pd_disaggregated")
        self.assertEqual(cfg.gateway.max_rps, 2000.0)
        self.assertAlmostEqual(cfg.gateway.base_latency_s, 1.5e-3)
        self.assertAlmostEqual(cfg.gateway.service_s, 1 / 2000)
        # Prefill role lives on node-p0 (hgx-b300-8gpu: 32 cores @ 450k tok/s).
        self.assertEqual(cfg.tokenizer.cores, 32)
        self.assertEqual(cfg.tokenizer.tokens_per_core_sec, 450000.0)
        self.assertEqual((cfg.prefill.role, cfg.prefill.workers, cfg.prefill.chunk_size), ("prefill", 4, 16384))
        self.assertEqual((cfg.decode.role, cfg.decode.workers, cfg.decode.max_running_requests), ("decode", 4, 256))
        self.assertTrue(cfg.radix_cache)
        self.assertTrue(cfg.layerwise_async)

    def test_colocated_and_defaults(self):
        topo = ClusterTopology.load(HETERO)
        dep = copy.deepcopy(load(PD_HETERO))
        dep["mode"] = "colocated"
        dep["kv_cache"] = {}
        cfg = build_config(topo, dep, role="decode")
        self.assertEqual(cfg.mode, "colocated")
        self.assertIsNone(cfg.decode)
        self.assertEqual(cfg.prefill.role, "decode")
        self.assertEqual(cfg.tokenizer.tokens_per_core_sec, 400000.0)  # H200 node profile
        self.assertTrue(cfg.radix_cache)
        self.assertFalse(cfg.layerwise_async)
        with self.assertRaises(ValueError):
            build_config(topo, dep, role="ghost")
        no_gw = copy.deepcopy(topo)
        no_gw.cluster_nodes = [n for n in no_gw.cluster_nodes if n["kind"] != "gateway"]
        self.assertEqual(build_config(no_gw, dep).gateway.service_s, 0.0)

    def test_request_spec(self):
        sc = {"name": "s", "phase": "decode", "context_len": 100, "output_len": 10,
              "prefix_hit_rate": 0.5, "concurrency_list": [1, 4], "slo": {"ttft_p90_s": 1}}
        spec = RequestSpec.from_scenario(sc)
        self.assertEqual((spec.context_len, spec.new_input_len, spec.output_len), (100, None, 10))
        self.assertEqual(spec.concurrency_list, (1, 4))
        self.assertEqual(spec.sample(random.Random(0)), (100, 100, 10))
        u = RequestSpec(context_len=1000, output_len=100, distribution="uniform", jitter=0.2)
        rng = random.Random(1)
        for _ in range(200):
            c, t, o = u.sample(rng)
            self.assertTrue(800 <= c <= 1200 and 800 <= t <= 1200 and 80 <= o <= 120)
        for bad in ({"context_len": 0}, {"context_len": 1, "prefix_hit_rate": 1.0},
                    {"context_len": 1, "distribution": "zipf"}, {"context_len": 1, "jitter": 1.5}):
            with self.assertRaises(ValueError):
                RequestSpec(**bad)


if __name__ == "__main__":
    unittest.main()
