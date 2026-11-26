"""Guard tests: fixture symbolic dimensions are well-formed (Issue #20).

Every tensor dimension of every structural fixture graph must evaluate with
``evaluate_dimension`` given integer bindings for *exactly* the names declared
in ``graph.symbolic_dims`` -- no undeclared symbols (e.g. the former bogus
``"VIS_HVIS_HVIS_H"`` produced by ``3 * "VIS_H"`` string repetition) -- and
every fixture must simulate end-to-end via ``simulate_step`` for prefill and
decode with those bindings alone.
"""

from __future__ import annotations

import ast
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixtures import parallelism_matrix  # noqa: E402
from fixtures.models import build_all_simgraphs, mini_vlm  # noqa: E402
from passes_support import ROOT, single_role_deployment  # noqa: E402
from roofsim.engine.dag_scheduler import simulate_step  # noqa: E402
from roofsim.hardware.topology import ClusterTopology  # noqa: E402
from roofsim.ir.simgraph import SimGraph, evaluate_dimension  # noqa: E402

B300_CLUSTER = ROOT / "configs" / "hardware" / "cluster_b300_single_node.json"
FREE_SYMBOL_VALUE = 16


def _graphs() -> dict[str, SimGraph]:
    graphs = build_all_simgraphs()
    graphs["mini_pd"] = parallelism_matrix.build_pd_simgraph()
    return graphs


def _declared_bindings(graph: SimGraph) -> dict[str, int]:
    """Integer bindings for exactly the identifier names in ``symbolic_dims``."""
    out: dict[str, int] = {}
    for name, value in graph.symbolic_dims.items():
        if not name.isidentifier():
            continue  # derived expression keys such as "M_vis+M"
        out[name] = value if isinstance(value, int) and not isinstance(value, bool) \
            else FREE_SYMBOL_VALUE
    return out


def _referenced_names(dim: str) -> set[str]:
    tree = ast.parse(dim, mode="eval")
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}


def _iter_dims(graph: SimGraph):
    for node in graph.nodes:
        for t in node.inputs + node.weights + node.outputs:
            for dim in t.shape:
                yield node.node_id, t.name, dim


class TestFixtureSymbolicDims(unittest.TestCase):
    def test_all_dims_reference_only_declared_symbols(self):
        for gname, graph in _graphs().items():
            declared = set(_declared_bindings(graph))
            for nid, tname, dim in _iter_dims(graph):
                if not isinstance(dim, str):
                    continue
                with self.subTest(graph=gname, node=nid, tensor=tname, dim=dim):
                    undeclared = _referenced_names(dim) - declared
                    self.assertFalse(undeclared, f"undeclared symbols {sorted(undeclared)}")

    def test_all_dims_evaluate_with_declared_bindings(self):
        for gname, graph in _graphs().items():
            bindings = _declared_bindings(graph)
            for nid, tname, dim in _iter_dims(graph):
                with self.subTest(graph=gname, node=nid, tensor=tname, dim=dim):
                    value = evaluate_dimension(dim, bindings)
                    self.assertIsInstance(value, int)
                    self.assertGreaterEqual(value, 0)

    def test_no_int_times_str_artifacts(self):
        """A symbol repeated back-to-back (``"XX"`` from ``2 * "X"``) is never valid."""
        for gname, graph in _graphs().items():
            declared = sorted(_declared_bindings(graph), key=len)
            for nid, tname, dim in _iter_dims(graph):
                if not isinstance(dim, str):
                    continue
                for sym in declared:
                    with self.subTest(graph=gname, node=nid, tensor=tname, sym=sym):
                        self.assertNotIn(sym * 2, dim)

    def test_vlm_vit_qkv_is_three_times_vis_h(self):
        graph = mini_vlm.build_simgraph()
        bindings = _declared_bindings(graph)
        vis_h = bindings["VIS_H"]
        node = next(n for n in graph.nodes if n.node_id == "vit_qkv")
        self.assertEqual(evaluate_dimension(node.weights[0].shape[1], bindings), 3 * vis_h)
        self.assertEqual(evaluate_dimension(node.outputs[0].shape[1], bindings), 3 * vis_h)


class TestFixturesSimulateWithDeclaredBindings(unittest.TestCase):
    def test_simulate_step_prefill_and_decode(self):
        topo = ClusterTopology.load(B300_CLUSTER)
        dep = single_role_deployment()
        for gname, graph in _graphs().items():
            bindings = _declared_bindings(graph)
            for phase in ("prefill", "decode"):
                with self.subTest(graph=gname, phase=phase):
                    r = simulate_step(graph, topo, dep, "worker", phase, bindings)
                    self.assertTrue(math.isfinite(r.total_step_ms))
                    self.assertGreaterEqual(r.total_step_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
