"""GPU-gated live test of the online torch.compile hook (M4-01c, Issue #61).

Skipped unless ``ROOFSIM_LIVE_GPU=<index>`` is set.  Then it runs
``scripts/live_capture.py`` on that ONE GPU -- the script itself refuses to
start if the GPU has any compute process -- with a local model
(``ROOFSIM_LIVE_MODEL``, default ``/mnt/cpfs/zbl-cpfs-new/Models/Qwen3-1.7B``)
and asserts on the stitched model graph.  CI never sets the variable.

    ROOFSIM_LIVE_GPU=0 <python with torch + sglang> -m pytest tests/live -v

``ROOFSIM_LIVE_OUT=<dir>`` keeps the capture (default: a temporary dir).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
for _p in (str(ROOT / "src"), str(ROOT / "tests"), str(ROOT / "tests" / "model_suite"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from roofsim.ir.simgraph import OpType, SimGraph  # noqa: E402

GPU = os.environ.get("ROOFSIM_LIVE_GPU", "").strip()
MODEL = os.environ.get("ROOFSIM_LIVE_MODEL", "/mnt/cpfs/zbl-cpfs-new/Models/Qwen3-1.7B")
TIMEOUT_S = int(os.environ.get("ROOFSIM_LIVE_TIMEOUT", "2400"))


def _skip_reason() -> str | None:
    if not GPU:
        return "ROOFSIM_LIVE_GPU not set (GPU-gated live test)"
    if not GPU.isdigit():
        return f"ROOFSIM_LIVE_GPU must be a GPU index, got {GPU!r}"
    if not (Path(MODEL) / "config.json").exists():
        return f"model not found: {MODEL}"
    if shutil.which("nvidia-smi") is None:
        return "nvidia-smi not found"
    try:
        import sglang  # noqa: F401
        import torch  # noqa: F401
    except ImportError as exc:
        return f"torch + sglang required: {exc}"
    return None


SKIP = _skip_reason()


@unittest.skipIf(SKIP is not None, SKIP or "")
class LiveSGLangCaptureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import live_capture

        gpu = int(GPU)
        busy = live_capture.gpu_compute_pids(gpu)
        if busy:
            raise unittest.SkipTest(f"GPU {gpu} is busy (compute processes {busy}); not running")
        keep = os.environ.get("ROOFSIM_LIVE_OUT")
        cls._tmp = None if keep else tempfile.TemporaryDirectory(prefix="roofsim_live_")
        cls.out = Path(keep or cls._tmp.name)
        cmd = [sys.executable, str(ROOT / "scripts" / "live_capture.py"), "--model", MODEL, "--gpu", str(gpu),
               "--out", str(cls.out)]
        cls.proc = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S, check=False)
        summary = cls.out / "summary.json"
        cls.summary = json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else {}
        cls.config = json.loads((Path(MODEL) / "config.json").read_text(encoding="utf-8"))
        cls.graph = None
        for report in (cls.summary.get("stitch") or {}).values():
            if report.get("model_graph"):
                pid_dir = next(p for p in cls.out.iterdir() if (p / report["model_graph"]).exists())
                cls.graph = SimGraph.load(pid_dir / report["model_graph"])
                cls.report = report
                break

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp is not None:
            cls._tmp.cleanup()

    def test_run_succeeds_and_cleans_up(self) -> None:
        self.assertEqual(self.proc.returncode, 0, self.proc.stdout[-2000:] + self.proc.stderr[-2000:])
        gen = self.summary["generation"]
        self.assertEqual(len(gen["outputs"]), len(gen["prompts"]))
        self.assertTrue(all(isinstance(t, str) and t.strip() for t in gen["outputs"]), gen["outputs"])
        self.assertEqual(self.summary["pids_still_on_gpu"], [])

    def test_stitched_graph(self) -> None:
        self.assertIsNotNone(self.graph, json.dumps(self.summary.get("stitch"), default=str)[:2000])
        g = self.graph
        self.assertEqual(g.validate(), [])
        self.assertEqual(self.report["errors"], [])
        ops = Counter(n.op_type for n in g.nodes)
        for op in (OpType.ATTENTION, OpType.GEMM, OpType.NORM, OpType.LM_HEAD, OpType.EMBEDDING):
            self.assertGreater(ops[op], 0, op)
        repeats = [lg.repeat for lg in g.layer_groups]
        self.assertIn(self.config["num_hidden_layers"], repeats)
        self.assertEqual(sorted(g.symbolic_dims), ["B", "S_ctx", "S_new"])
        attn = next(n for n in g.nodes if n.op_type is OpType.ATTENTION)
        self.assertEqual(attn.attributes["num_q_heads"], self.config["num_attention_heads"])
        self.assertEqual(attn.attributes["num_kv_heads"], self.config["num_key_value_heads"])
        for fwd in self.report["forwards"]:
            self.assertEqual(fwd["unrecovered_boundaries"], [])
        self.assertGreaterEqual(len(self.report["compiled_token_counts"]), 2)

    def test_simulates_on_b300(self) -> None:
        self.assertIsNotNone(self.graph)
        import manifest
        import simulation

        sim = dict(manifest.load("sglang")["simulation"], chips=["B300"])
        for phase in ("prefill", "decode"):
            results, errors = simulation.simulate_matrix(self.graph, phase, sim)
            self.assertEqual(errors, [], phase)
            lowered, _result = results[("none", "TP", "B300")]
            self.assertEqual(simulation.tp_all_reduce_count(lowered), 2 * self.config["num_hidden_layers"])


if __name__ == "__main__":
    unittest.main()
