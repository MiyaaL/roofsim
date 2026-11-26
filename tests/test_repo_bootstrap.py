"""Milestone M0 bootstrap smoke tests (runs on pure Python stdlib or pytest)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from roofsim import cli  # noqa: E402
from roofsim.frontends.spec_builder import SpecGraphBuilder  # noqa: E402
from roofsim.hardware.topology import ClusterTopology  # noqa: E402
from roofsim.ir.simgraph import LayerGroup, OpType, SimEdge, SimGraph, SimNode, TensorMeta  # noqa: E402

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _hermetic  # noqa: E402


class TestRepoBootstrap(unittest.TestCase):
    def test_all_schemas_and_labels_are_valid_json(self) -> None:
        json_files = [
            ROOT / ".github" / "labels.json",
            ROOT / "schemas" / "simgraph.schema.json",
            ROOT / "schemas" / "cluster_hardware.schema.json",
            ROOT / "schemas" / "deployment.schema.json",
            ROOT / "schemas" / "workload.schema.json",
        ]
        for path in json_files:
            self.assertTrue(path.exists(), f"Missing required file: {path}")
            parsed = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(parsed, f"Empty JSON file: {path}")

    def test_sample_cluster_topology_validates(self) -> None:
        topo = ClusterTopology.load(ROOT / "configs" / "hardware" / "cluster_b300_single_node.json")
        self.assertEqual(topo.validate(), [])
        self.assertIn("B300", topo.chip_profiles)
        self.assertIn("H200", topo.chip_profiles)
        self.assertEqual(topo.chip_profiles["H200"]["precision_capabilities"]["fp4"], "dequant_to_fp8")

    def test_simgraph_roundtrip_and_cycle_detection(self) -> None:
        graph = (
            SpecGraphBuilder("mini-gqa-test", model_name="MiniGQA")
            .add_layer_group(LayerGroup(group_id="dec_block", repeat=4, stage="decoder"))
            .add_node(
                SimNode(
                    node_id="qkv_proj",
                    op_type=OpType.GEMM,
                    layer_group_id="dec_block",
                    inputs=[TensorMeta("x", ["M", 1024], "bf16")],
                    weights=[TensorMeta("w_qkv", [1024, 1536], "fp8")],
                    outputs=[TensorMeta("qkv", ["M", 1536], "bf16")],
                    compute_dtype="fp8",
                )
            )
            .add_node(
                SimNode(
                    node_id="gqa_attn",
                    op_type=OpType.ATTENTION,
                    layer_group_id="dec_block",
                    inputs=[TensorMeta("qkv", ["M", 1536], "bf16")],
                    outputs=[TensorMeta("attn_out", ["M", 1024], "bf16")],
                    compute_dtype="bf16",
                    attributes={"attention_kind": "gqa", "num_q_heads": 16, "num_kv_heads": 4},
                )
            )
            .connect("qkv_proj", "gqa_attn", tensor_name="qkv")
            .build()
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "mini_gqa.simgraph.json"
            graph.save(out_path)
            reloaded = SimGraph.load(out_path)
            self.assertEqual(reloaded.validate(), [])
            self.assertEqual(reloaded.to_dict(), graph.to_dict())

        # Verify cycle rejection
        cyclic = SimGraph.from_dict(graph.to_dict())
        cyclic.edges.append(SimEdge(src="gqa_attn", dst="qkv_proj"))
        errs = cyclic.validate()
        self.assertTrue(any("cycle" in e.lower() for e in errs))

    def test_cli_validate_sample_configs(self) -> None:
        rc = cli.main([
            "validate",
            str(ROOT / "configs" / "hardware" / "cluster_b300_single_node.json"),
            str(ROOT / "configs" / "deployments" / "pd_dep4_megamoe.json"),
            str(ROOT / "configs" / "workloads" / "sweep_prefill_decode.json"),
        ])
        self.assertEqual(rc, 0)

    def test_gh_ops_and_bootstrap_dry_run(self) -> None:
        r1 = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "gh_ops.py"), "--dry-run", "sync-labels"],
            capture_output=True,
            text=True,
            check=False,
            env=_hermetic.hermetic_env(),
        )
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertIn("[DRY-RUN]", r1.stdout)

        r2 = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "bootstrap_issues.py"), "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
            env=_hermetic.hermetic_env(),
        )
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertIn("[M1-01]", r2.stdout)
        self.assertIn("[M2-04]", r2.stdout)


if __name__ == "__main__":
    unittest.main()
