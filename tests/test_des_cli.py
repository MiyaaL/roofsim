"""M4-02 acceptance 6 (end-to-end ``roofsim des``), 3 (CLI determinism) and 7
(performance: 1e5 decode iterations with the memoised L1 oracle)."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from cli_support import ROOT, run_cli
from des_support import DES_WORKLOAD, GRAPH, HETERO, PD_HETERO, load
from roofsim.des import RequestSpec, build_from_documents, run_point
from roofsim.des.export import REQUESTS_CSV, SWEEP_COLUMNS
from roofsim.hardware.topology import ClusterTopology
from roofsim.ir.simgraph import SimGraph


def des_args(*extra: str) -> list[str]:
    return ["des", "--graph", str(GRAPH), "--hardware", str(HETERO), "--deployment", str(PD_HETERO),
            "--workload", str(DES_WORKLOAD), *extra]


class TestDesCli(unittest.TestCase):
    def test_end_to_end_sweep_with_all_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = run_cli(des_args("--concurrency", "1,8,32,128", "--requests", "400",
                                              "--warmup", "20", "--out", tmp,
                                              "--format", "table,json,csv,perfetto"))
            self.assertEqual(code, 0, err)
            self.assertIn("inflection concurrency = 32", out)
            for name in ("des_summary.txt", "des_results.json", "des_sweep.csv", REQUESTS_CSV,
                         "des_trace.perfetto.json"):
                self.assertTrue((Path(tmp) / name).is_file(), name)
            doc = json.loads((Path(tmp) / "des_results.json").read_text())
            self.assertEqual(doc["format"], "roofsim.des.v0.1")
            self.assertEqual(doc["config"]["mode"], "pd_disaggregated")
            self.assertEqual(doc["sweep"]["values"], [1, 8, 32, 128])
            self.assertEqual(doc["sweep"]["inflection"], 32)
            self.assertEqual(doc["sweep"]["slo_met"], [True, True, True, False])
            for run in doc["runs"]:
                m = run["metrics"]
                self.assertEqual(m["requests"]["completed"], 400)
                self.assertTrue(m["tokens"]["conserved"])
                self.assertEqual(len(run["requests"]), 400)
                for key in ("ttft_s", "tpot_s", "e2e_s"):
                    self.assertTrue(set(m[key]) >= {"avg", "p50", "p90", "p99"})
            with (Path(tmp) / "des_sweep.csv").open() as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 4)
            self.assertEqual(list(rows[0]), list(SWEEP_COLUMNS))
            with (Path(tmp) / REQUESTS_CSV).open() as fh:
                self.assertEqual(sum(1 for _ in csv.DictReader(fh)), 1600)
            trace = json.loads((Path(tmp) / "des_trace.perfetto.json").read_text())
            self._check_trace(trace, n_points=4)

    def _check_trace(self, trace: dict, n_points: int) -> None:
        ev = trace["traceEvents"]
        procs = {e["pid"] for e in ev if e["ph"] == "M" and e["name"] == "process_name"}
        self.assertEqual(procs, set(range(1, n_points + 1)))
        names = {(e["pid"], e["tid"]): e["args"]["name"] for e in ev if e["name"] == "thread_name"}
        tracks = {n.split("[")[0] for n in names.values()}
        self.assertTrue({"gateway", "tokenizer", "prefill", "decode"} <= tracks, tracks)
        lanes: dict[tuple[int, int], list[dict]] = {}
        for e in ev:
            if e["ph"] == "X":
                self.assertGreaterEqual(e["dur"], 0.0)
                self.assertIn((e["pid"], e["tid"]), names)
                lanes.setdefault((e["pid"], e["tid"]), []).append(e)
        self.assertTrue(lanes)
        for lane in lanes.values():
            for a, b in zip(lane, lane[1:], strict=False):
                self.assertLessEqual(a["ts"] + a["dur"], b["ts"] + 1e-6)

    def test_rate_sweep_and_duration(self):
        code, out, err = run_cli(des_args("--rate", "100,1000", "--duration", "0.5", "--seed", "3"))
        self.assertEqual(code, 0, err)
        self.assertIn("sweep over rate", out)
        self.assertIn("rate=100", out)

    def test_cli_json_is_deterministic_per_seed(self):
        def doc(seed: str) -> str:
            with tempfile.TemporaryDirectory() as tmp:
                code, _, err = run_cli(des_args("--rate", "500", "--requests", "150", "--seed", seed,
                                                "--size-dist", "uniform", "--size-jitter", "0.3",
                                                "--out", tmp, "--format", "json"))
                self.assertEqual(code, 0, err)
                return (Path(tmp) / "des_results.json").read_text()

        a, b, c = doc("11"), doc("11"), doc("12")
        self.assertEqual(a, b)
        self.assertNotEqual(json.loads(a)["runs"], json.loads(c)["runs"])

    def test_usage_errors(self):
        cases = [
            des_args("--concurrency", "1", "--rate", "5"),
            des_args("--concurrency", "0"),
            des_args("--concurrency", "x"),
            des_args("--format", "xlsx"),
            des_args("--format", "json"),  # needs --out
            des_args("--scenario", "nope"),
            des_args("--requests", "0"),
            des_args("--warmup", "-1"),
        ]
        for argv in cases:
            with self.subTest(argv=argv[-2:]):
                code, _, err = run_cli(argv)
                self.assertEqual(code, 2, err)
                self.assertIn("error:", err)
        argv = des_args()
        argv[argv.index("--graph") + 1] = str(ROOT / "nope.json")
        self.assertEqual(run_cli(argv)[0], 2)

    def test_runs_with_torch_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = (
                "import sys; sys.modules['torch'] = None\n"
                "from roofsim.cli import main\n"
                f"rc = main({des_args('--concurrency', '1,4', '--requests', '50', '--out', tmp, '--format', 'json,perfetto')!r})\n"
                "assert 'torch' not in [m for m in sys.modules if sys.modules[m] is not None]\n"
                "sys.exit(rc)\n"
            )
            env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
            proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                                  timeout=120)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue((Path(tmp) / "des_results.json").is_file())


class TestPerformance(unittest.TestCase):
    def test_1e5_decode_iterations_under_10s(self):
        graph, topo = SimGraph.load(GRAPH), ClusterTopology.load(HETERO)
        cfg, oracle, _ = build_from_documents(graph, topo, load(PD_HETERO), load(DES_WORKLOAD))
        spec = RequestSpec(context_len=2048, output_len=4096, prefix_hit_rate=0.25)
        t0 = time.perf_counter()
        run = run_point(cfg, oracle, spec, concurrency=32, requests=400, include_requests=False)
        elapsed = time.perf_counter() - t0
        steps = run.point["metrics"]["stages"]["decode"]["steps"]
        stats = oracle.stats()
        print(f"\n[des-perf] {steps} decode iterations in {elapsed:.2f} s "
              f"({stats['unique_states']} L1 calls, {stats['hits']}/{stats['calls']} memo hits)")
        self.assertGreaterEqual(steps, 100_000)
        self.assertLess(elapsed, 10.0)
        self.assertLess(stats["unique_states"], stats["calls"] / 100)


if __name__ == "__main__":
    unittest.main()
