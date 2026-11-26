"""End-to-end tests for ``roofsim simulate`` / ``roofsim sweep`` (M1-05)."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cli_support import (  # noqa: E402
    DEPLOYMENT,
    HARDWARE,
    ROOT,
    SAMPLE_GRAPH_NAMES,
    WORKLOAD,
    base_args,
    graph_path,
    load_json,
    run_cli,
)
from roofsim.cost.roofline import CostModelConfig  # noqa: E402
from roofsim.engine.dag_scheduler import simulate_step  # noqa: E402
from roofsim.engine.sweep import (  # noqa: E402
    UnboundSymbolsError,
    UsageError,
    build_sweep_params,
    derive_metrics,
    parse_param,
    resolve_bindings,
    run_sweep,
    scenario_bindings,
    select_role,
    select_scenarios,
)
from roofsim.exporters.json_export import load_json as load_results  # noqa: E402
from roofsim.hardware.topology import ClusterTopology  # noqa: E402
from roofsim.ir.simgraph import SimGraph, SimNode, TensorMeta  # noqa: E402

ALL_FORMATS = "table,json,csv,perfetto,xlsx,html"


def _direct(graph_name: str, scenario: dict, deployment: dict | None = None, mode: str | None = None):
    graph = SimGraph.load(graph_path(graph_name))
    topo = ClusterTopology.load(HARDWARE)
    dep = deployment or load_json(DEPLOYMENT)
    phase = scenario["phase"]
    bindings = {
        "B": scenario.get("batch_size_per_gpu", 1),
        "S_new": scenario.get("new_input_len", 1),
        "S_ctx": scenario["context_len"],
    }
    bindings["M"] = bindings["B"] * bindings["S_new"]
    for k, v in graph.symbolic_dims.items():
        if isinstance(v, int):
            bindings.setdefault(k, v)
    cfg = CostModelConfig.from_deployment(dep, **({"mode": mode} if mode else {}))
    return simulate_step(graph, topo, dep, phase, phase, bindings, cfg, scenario_name=scenario["name"])


class TestSampleGraphs(unittest.TestCase):
    def test_sample_graphs_validate_and_are_up_to_date(self):
        for name in SAMPLE_GRAPH_NAMES:
            code, out, _ = run_cli(["validate", str(graph_path(name))])
            self.assertEqual(code, 0, out)
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "gen_sample_graphs.py"), "--check"],
            capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_no_vlm_sample(self):
        self.assertFalse(any("vlm" in p.name for p in (ROOT / "configs" / "graphs").iterdir()))


class TestSimulateEndToEnd(unittest.TestCase):
    def test_cli_numbers_equal_direct_simulate_step(self):
        wl = load_json(WORKLOAD)
        for name in SAMPLE_GRAPH_NAMES:
            with tempfile.TemporaryDirectory() as d, self.subTest(graph=name):
                code, out, err = run_cli(
                    ["simulate", *base_args(graph_path(name)), "--out", d, "--format", ALL_FORMATS]
                )
                self.assertEqual(code, 0, err)
                self.assertIn("step_ms", out)
                for f in ("results.json", "ops.csv", "summary.csv", "trace.perfetto.json",
                          "report.xlsx", "report.html", "summary.txt"):
                    self.assertTrue((Path(d) / f).is_file(), f)
                records = load_results(Path(d) / "results.json")
                self.assertEqual([r.scenario for r in records], [s["name"] for s in wl["scenarios"]])
                for rec, sc in zip(records, wl["scenarios"], strict=True):
                    ref = _direct(name, sc)
                    self.assertEqual(rec.role, sc["phase"])
                    self.assertEqual(rec.result.total_step_ms, ref.total_step_ms)
                    self.assertEqual(rec.result.hbm_peak_gb, ref.hbm_peak_gb)
                    self.assertEqual(rec.result.bindings, ref.bindings)
                    self.assertEqual(
                        [o.t_total_ms for o in rec.result.op_results],
                        [o.t_total_ms for o in ref.op_results],
                    )
                    self.assertEqual(rec.result.trace_events, ref.trace_events)

    def test_derived_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            code, _, err = run_cli(["simulate", *base_args(), "--out", d, "--format", "json"])
            self.assertEqual(code, 0, err)
            pre, dec = load_results(Path(d) / "results.json")
        topo = ClusterTopology.load(HARDWARE)
        wl = load_json(WORKLOAD)
        util = wl["pricing"]["utilization"]
        # prefill: tokens/s = B * S_new / step
        m = pre.metrics
        self.assertAlmostEqual(m["tokens_per_s"], 1 * 32768 / (m["step_ms"] / 1e3))
        self.assertEqual(m["ttft_ms"], m["step_ms"])
        self.assertIsNone(m["tpot_ms"])
        self.assertIsNone(m["slo_pass"])  # no SLO on the prefill scenario
        # decode: TPOT = step, tokens/s/gpu = B / step, SLO tpot_p50 50 ms
        m = dec.metrics
        self.assertEqual(m["tpot_ms"], m["step_ms"])
        self.assertAlmostEqual(m["tokens_per_s_per_gpu"], 16 / (m["step_ms"] / 1e3))
        self.assertIs(m["slo_pass"], m["step_ms"] <= 50.0)
        self.assertEqual(m["n_gpus"], 4)
        placements = topo.resolve_rank_bindings(["node-0:4-7"])
        hourly = topo.role_hourly_cost_cny(placements)
        self.assertAlmostEqual(m["role_hourly_cost_cny"], hourly)
        self.assertAlmostEqual(
            m["cny_per_m_tokens"], hourly / (m["tokens_per_s_per_gpu"] * 4 * 3600 * util) * 1e6
        )

    def test_scenario_role_mode_and_bind(self):
        with tempfile.TemporaryDirectory() as d:
            code, _, err = run_cli([
                "simulate", *base_args(), "--scenario", "decode_32k_bs16", "--mode", "calibrated",
                "--bind", "B=4", "--out", d, "--format", "json",
            ])
            self.assertEqual(code, 0, err)
            (rec,) = load_results(Path(d) / "results.json")
        self.assertEqual(rec.scenario, "decode_32k_bs16")
        self.assertEqual(rec.mode, "calibrated")
        self.assertEqual(rec.result.bindings["B"], 4)
        self.assertEqual(rec.result.bindings["M"], 4)  # derived from the overridden B
        sc = dict(select_scenarios(load_json(WORKLOAD), "decode_32k_bs16")[0], batch_size_per_gpu=4)
        self.assertEqual(rec.result.total_step_ms, _direct("mini_sparse_moe", sc, mode="calibrated").total_step_ms)

    def test_explicit_role_override(self):
        with tempfile.TemporaryDirectory() as d:
            code, _, err = run_cli([
                "simulate", *base_args(), "--scenario", "decode_32k_bs16", "--role", "prefill",
                "--out", d, "--format", "json",
            ])
            self.assertEqual(code, 0, err)
            (rec,) = load_results(Path(d) / "results.json")
        self.assertEqual((rec.role, rec.phase), ("prefill", "decode"))

    def test_deployment_fusion_flags_map_to_config(self):
        dep = load_json(DEPLOYMENT)
        dep["fusions"]["enable_launch_floor"] = True
        with tempfile.TemporaryDirectory() as d:
            dp = Path(d) / "dep.json"
            dp.write_text(json.dumps(dep))
            code, _, err = run_cli([
                "simulate", *base_args(deployment=dp), "--scenario", "decode_32k_bs16",
                "--out", d, "--format", "json",
            ])
            self.assertEqual(code, 0, err)
            (rec,) = load_results(Path(d) / "results.json")
        self.assertTrue(all(o.t_launch_ms > 0 for o in rec.result.op_results))
        sc = select_scenarios(load_json(WORKLOAD), "decode_32k_bs16")[0]
        self.assertEqual(rec.result.total_step_ms, _direct("mini_sparse_moe", sc, deployment=dep).total_step_ms)

    def test_table_only_prints_to_stdout_without_out(self):
        code, out, err = run_cli(["simulate", *base_args()])
        self.assertEqual(code, 0, err)
        self.assertIn("prefill_32k_cold", out)
        self.assertIn("Top", out)


class TestSweepEndToEnd(unittest.TestCase):
    def test_2x2_sweep_matches_direct_and_is_deterministic(self):
        argv = ["sweep", *base_args(), "--scenario", "decode_32k_bs16",
                "--param", "batch_size_per_gpu=8,32", "--param", "roles.decode.ep=2,4"]
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            code, out, err = run_cli([*argv, "--out", d1, "--format", ALL_FORMATS])
            self.assertEqual(code, 0, err)
            self.assertIn("4 point(s): 4 ok", out)
            code2, _, _ = run_cli([*argv, "--out", d2, "--format", "json,csv,xlsx"])
            self.assertEqual(code2, 0)
            recs = load_results(Path(d1) / "results.json")
            self.assertEqual(
                (Path(d1) / "summary.csv").read_text(), (Path(d2) / "summary.csv").read_text()
            )
            self.assertEqual((Path(d1) / "report.xlsx").read_bytes(), (Path(d2) / "report.xlsx").read_bytes())
        self.assertEqual(
            [r.params for r in recs],
            [
                {"batch_size_per_gpu": 8, "roles.decode.ep": 2},
                {"batch_size_per_gpu": 8, "roles.decode.ep": 4},
                {"batch_size_per_gpu": 32, "roles.decode.ep": 2},
                {"batch_size_per_gpu": 32, "roles.decode.ep": 4},
            ],
        )
        self.assertEqual([r.point_index for r in recs], [0, 1, 2, 3])
        base_sc = select_scenarios(load_json(WORKLOAD), "decode_32k_bs16")[0]
        for r in recs:
            dep = load_json(DEPLOYMENT)
            dep["roles"]["decode"]["ep"] = r.params["roles.decode.ep"]
            sc = dict(base_sc, batch_size_per_gpu=r.params["batch_size_per_gpu"])
            self.assertEqual(r.result.total_step_ms, _direct("mini_sparse_moe", sc, deployment=dep).total_step_ms)

    def test_invalid_points_become_error_rows(self):
        with tempfile.TemporaryDirectory() as d:
            code, out, err = run_cli([
                "sweep", *base_args(), "--scenario", "decode_32k_bs16",
                "--param", "roles.decode.tp=1,2", "--param", "fusions.preset=none,bogus",
                "--out", d, "--format", "json,csv",
            ])
            self.assertEqual(code, 0, err)
            recs = load_results(Path(d) / "results.json")
        self.assertEqual([r.status for r in recs], ["ok", "error", "error", "error"])
        self.assertIn("node_bindings resolve to 4 ranks", recs[2].error)
        self.assertIn("Unknown fusion preset", recs[1].error)
        self.assertIsNone(recs[1].result)

    def test_all_points_failing_exits_1(self):
        code, _, _ = run_cli([
            "sweep", *base_args(), "--scenario", "decode_32k_bs16", "--param", "roles.decode.tp=2,4",
        ])
        self.assertEqual(code, 1)

    def test_symbol_and_context_param(self):
        graph = SimGraph.load(graph_path())
        topo = ClusterTopology.load(HARDWARE)
        dep = load_json(DEPLOYMENT)
        wl = load_json(WORKLOAD)
        params = build_sweep_params(["context_len=1024,2048", "TOP_K=1,2"], graph, dep)
        self.assertEqual([p.kind for p in params], ["scenario", "symbol"])
        recs = run_sweep(graph, topo, dep, wl["scenarios"], params)
        self.assertEqual(len(recs), 2 * 2 * 2)
        self.assertTrue(all(r.ok for r in recs), [r.error for r in recs])
        self.assertEqual(recs[0].result.bindings["S_ctx"], 1024)
        self.assertEqual(recs[0].result.bindings["TOP_K"], 1)
        self.assertEqual([r.scenario for r in recs], ["prefill_32k_cold"] * 4 + ["decode_32k_bs16"] * 4)


class TestNegative(unittest.TestCase):
    def test_missing_file(self):
        code, _, err = run_cli(["simulate", *base_args(graph="/nonexistent/g.simgraph.json")])
        self.assertEqual(code, 2)
        self.assertIn("not found", err)

    def test_wrong_document_kind(self):
        code, _, err = run_cli(["simulate", *base_args(graph=HARDWARE)])
        self.assertEqual(code, 1)
        self.assertIn("expected a simgraph", err)

    def test_unbound_symbol(self):
        g = SimGraph.load(graph_path())
        g.nodes[0].inputs.append(TensorMeta("extra", ["ZZ_FREE", "YY_FREE"], "bf16"))
        with tempfile.TemporaryDirectory() as d:
            gp = Path(d) / "g.simgraph.json"
            g.save(gp)
            code, _, err = run_cli(["simulate", *base_args(graph=gp)])
            self.assertEqual(code, 2)
            self.assertIn("YY_FREE, ZZ_FREE", err)
            code, _, err = run_cli(["simulate", *base_args(graph=gp), "--bind", "ZZ_FREE=2", "--bind", "YY_FREE=3"])
            self.assertEqual(code, 0, err)

    def test_unknown_scenario_and_role(self):
        code, _, err = run_cli(["simulate", *base_args(), "--scenario", "nope"])
        self.assertEqual(code, 2)
        self.assertIn("Unknown scenario 'nope'", err)
        code, _, err = run_cli(["simulate", *base_args(), "--role", "ghost"])
        self.assertEqual(code, 2)
        self.assertIn("Unknown role 'ghost'", err)

    def test_bad_param_bind_format(self):
        for extra in (["--param", "batch_size_per_gpu"], ["--param", "batch_size_per_gpu=a,b"],
                      ["--param", "not_a_symbol=1"], ["--param", "roles.ghost.tp=1"],
                      ["--param", "roles.decode=1"], ["--param", "B=1,", ],
                      ["--param", "B=1", "--param", "B=2"]):
            with self.subTest(extra=extra):
                code, _, err = run_cli(["sweep", *base_args(), *extra])
                self.assertEqual(code, 2, err)
                self.assertIn("--param", err)
        code, _, err = run_cli(["simulate", *base_args(), "--bind", "B=x"])
        self.assertEqual(code, 2)
        code, _, err = run_cli(["simulate", *base_args(), "--format", "pdf"])
        self.assertEqual(code, 2)
        self.assertIn("unknown --format", err)
        code, _, err = run_cli(["simulate", *base_args(), "--format", "json"])
        self.assertEqual(code, 2)
        self.assertIn("requires --out", err)
        code, _, _ = run_cli(["simulate", "--graph", "x"])  # argparse: missing required args
        self.assertEqual(code, 2)

    def test_simulation_error_exit_1(self):
        dep = load_json(DEPLOYMENT)
        dep["roles"]["decode"]["tp"] = 2
        with tempfile.TemporaryDirectory() as d:
            dp = Path(d) / "dep.json"
            dp.write_text(json.dumps(dep))
            code, _, err = run_cli(["simulate", *base_args(deployment=dp), "--scenario", "decode_32k_bs16"])
        self.assertEqual(code, 1)
        self.assertIn("simulation failed", err)

    def test_validate_and_info_unchanged(self):
        code, out, _ = run_cli(["validate", str(HARDWARE), str(DEPLOYMENT), str(WORKLOAD)])
        self.assertEqual(code, 0, out)
        code, out, _ = run_cli(["info"])
        self.assertEqual(code, 0)
        self.assertIn("RoofSim v", out)


class TestSweepUnits(unittest.TestCase):
    def test_parse_param(self):
        self.assertEqual(parse_param("a=1, 2"), ("a", ["1", "2"]))
        with self.assertRaises(UsageError):
            parse_param("=1")

    def test_scenario_bindings_defaults(self):
        self.assertEqual(scenario_bindings({"phase": "decode", "context_len": 8}), {"B": 1, "S_new": 1, "S_ctx": 8})
        self.assertEqual(scenario_bindings({"phase": "prefill", "context_len": 8}), {"B": 1, "S_new": 8, "S_ctx": 8})

    def test_resolve_bindings_expressions(self):
        g = SimGraph(
            graph_id="t", symbolic_dims={"D": "B * 2", "H": 16},
            nodes=[SimNode("n", "gemm", inputs=[TensorMeta("x", ["M", "D", "H"], "bf16")])],
        )
        b = resolve_bindings(g, {"B": 3, "S_new": 5, "S_ctx": 9})
        self.assertEqual((b["M"], b["D"], b["H"]), (15, 6, 16))
        self.assertEqual(resolve_bindings(g, {"B": 3, "S_new": 5}, {"M": 7})["M"], 7)
        g.nodes[0].inputs[0].shape.append("Q")
        with self.assertRaises(UnboundSymbolsError) as cm:
            resolve_bindings(g, {"B": 1, "S_new": 1})
        self.assertEqual(cm.exception.symbols, ["Q"])

    def test_select_role(self):
        dep = {"roles": {"worker": {}}}
        self.assertEqual(select_role(dep, "decode"), "worker")
        with self.assertRaises(UsageError):
            select_role({"roles": {"a": {}, "b": {}}}, "decode")

    def test_slo_ttft(self):
        g = SimGraph.load(graph_path())
        topo = ClusterTopology.load(HARDWARE)
        dep = load_json(DEPLOYMENT)
        sc = copy.deepcopy(select_scenarios(load_json(WORKLOAD), "prefill_32k_cold")[0])
        res = _direct("mini_sparse_moe", sc)
        sc["slo"] = {"ttft_avg_s": 1e-9}
        m = derive_metrics(res, sc, topo, dep, {})
        self.assertIs(m["slo_pass"], False)
        sc["slo"] = {"ttft_avg_s": 10.0, "tpot_p50_ms": 1e-9}  # tpot not applicable to prefill
        m = derive_metrics(res, sc, topo, dep, {})
        self.assertIs(m["slo_pass"], True)
        self.assertEqual(m["utilization"], 1.0)
        self.assertEqual(g.graph_id, "mini_sparse_moe")


class TestNoTorchCli(unittest.TestCase):
    def test_simulate_runs_with_torch_blocked(self):
        with tempfile.TemporaryDirectory() as d:
            code = (
                "import sys; sys.modules['torch'] = None\n"
                "from roofsim.cli import main\n"
                "sys.exit(main(sys.argv[1:]))\n"
            )
            argv = ["simulate", *base_args(), "--out", d, "--format", ALL_FORMATS]
            env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
            proc = subprocess.run([sys.executable, "-c", code, *argv], capture_output=True, text=True, env=env)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue((Path(d) / "report.xlsx").is_file())
            probe = (
                "import sys; sys.modules['torch'] = None\n"
                "import roofsim.cli, roofsim.engine.sweep, roofsim.exporters\n"
                "from roofsim.cli import main\n"
                "main(['info'])\n"
                "assert 'torch' not in [m for m in sys.modules if sys.modules[m] is not None]\n"
            )
            proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=env)
            self.assertEqual(proc.returncode, 0, proc.stderr)


if __name__ == "__main__":
    unittest.main()
