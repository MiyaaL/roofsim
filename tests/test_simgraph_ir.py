"""Unit tests for the canonical SimGraph IR (Milestone M1-01).

Covers the safe symbolic shape evaluator, tensor byte math, symbolic
specialization, layer-group phase filtering, layer-group unfolding and
deterministic topological ordering.  Pure stdlib only.
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from roofsim.ir.simgraph import (  # noqa: E402
    LayerGroup,
    OpType,
    SimEdge,
    SimGraph,
    SimNode,
    SymbolicEvalError,
    TensorMeta,
    UnboundSymbolError,
    evaluate_dimension,
    evaluate_shape_expr,
)


def _node(
    node_id: str,
    *,
    group: str | None = None,
    op_type: OpType = OpType.ELEMENTWISE,
    shape: list[int | str] | None = None,
) -> SimNode:
    shape = shape if shape is not None else [1]
    return SimNode(
        node_id=node_id,
        op_type=op_type,
        layer_group_id=group,
        inputs=[TensorMeta(f"{node_id}_in", list(shape), "bf16")],
        outputs=[TensorMeta(f"{node_id}_out", list(shape), "bf16")],
    )


def _graph(
    nodes: list[SimNode],
    edges: list[SimEdge],
    groups: list[LayerGroup] | None = None,
    symbolic_dims: dict[str, int | str] | None = None,
) -> SimGraph:
    return SimGraph(
        graph_id="test-graph",
        model_name="TestGraph",
        symbolic_dims=symbolic_dims or {},
        layer_groups=groups or [],
        nodes=nodes,
        edges=edges,
    )


class TestSymbolicEvaluator(unittest.TestCase):
    def test_basic_arithmetic_and_precedence(self) -> None:
        self.assertEqual(evaluate_shape_expr("M * B + 1", {"M": 4, "B": 8}), 33)
        self.assertEqual(evaluate_shape_expr("(M + 1) * 2", {"M": 4}), 10)
        self.assertEqual(evaluate_shape_expr("S_new - 2", {"S_new": 10}), 8)
        self.assertEqual(evaluate_shape_expr(" 12 ", {}), 12)
        self.assertEqual(evaluate_shape_expr("M - -2", {"M": 5}), 7)
        self.assertEqual(evaluate_shape_expr("+M", {"M": 5}), 5)

    def test_floor_and_true_division(self) -> None:
        self.assertEqual(evaluate_shape_expr("S_ctx // TP", {"S_ctx": 4096, "TP": 8}), 512)
        self.assertEqual(evaluate_shape_expr("S_ctx / TP", {"S_ctx": 4096, "TP": 8}), 512)
        self.assertEqual(evaluate_shape_expr("M / 3", {"M": 9}), 3)

    def test_zero_and_non_integer_division_rejected(self) -> None:
        for expr in ("M / 0", "M // 0", "M / (TP - TP)", "10 // (2 - 2)"):
            with self.subTest(expr=expr):
                with self.assertRaises(SymbolicEvalError):
                    evaluate_shape_expr(expr, {"M": 8, "TP": 8})
        with self.assertRaises(SymbolicEvalError):
            evaluate_shape_expr("M / 3", {"M": 10})

    def test_unbound_symbol_reports_name(self) -> None:
        with self.assertRaises(UnboundSymbolError) as ctx:
            evaluate_shape_expr("B * S_new", {"B": 2})
        self.assertEqual(ctx.exception.symbol, "S_new")
        # Unbound errors remain ValueError-compatible for callers.
        self.assertIsInstance(ctx.exception, ValueError)

    def test_unsupported_syntax_is_rejected(self) -> None:
        unsafe = [
            "M ** 2",
            "__import__('os')",
            "(1).__class__",
            "a if b else c",
            "lambda: 1",
            "M & 1",
            "M and B",
            "True",
            "1.5",
            "'x' * 3",
            "M +",
            "",
            "[M]",
        ]
        for expr in unsafe:
            with self.subTest(expr=expr):
                with self.assertRaises(SymbolicEvalError):
                    evaluate_shape_expr(expr, {"M": 4, "B": 2, "a": 1, "b": 1, "c": 1})

    def test_bindings_must_be_integers(self) -> None:
        with self.assertRaises(SymbolicEvalError):
            evaluate_shape_expr("M", {"M": True})
        with self.assertRaises(SymbolicEvalError):
            evaluate_shape_expr("M", {"M": 2.0})

    def test_evaluate_dimension(self) -> None:
        self.assertEqual(evaluate_dimension(7), 7)
        self.assertEqual(evaluate_dimension(0), 0)
        self.assertEqual(evaluate_dimension("M + 1", {"M": 3}), 4)
        with self.assertRaises(SymbolicEvalError):
            evaluate_dimension(-1)
        with self.assertRaises(SymbolicEvalError):
            evaluate_dimension("M - 5", {"M": 3})
        with self.assertRaises(SymbolicEvalError):
            evaluate_dimension(2.5)  # type: ignore[arg-type]


class TestTensorByteMath(unittest.TestCase):
    def test_numel_with_and_without_bindings(self) -> None:
        tensor = TensorMeta("act", ["B", "S_new", "H"], "bf16")
        self.assertEqual(tensor.numel({"B": 4, "S_new": 128, "H": 4096}), 4 * 128 * 4096)
        self.assertEqual(TensorMeta("w", [8, 16], "bf16").numel(), 128)
        with self.assertRaises(UnboundSymbolError):
            tensor.numel({"B": 4})

    def test_numel_supports_expressions(self) -> None:
        tensor = TensorMeta("q", ["M * TP", "S_ctx // TP"], "fp8")
        self.assertEqual(tensor.numel({"M": 2, "TP": 4, "S_ctx": 64}), 8 * 16)

    def test_nbytes_for_each_quant_recipe(self) -> None:
        numel = 4096
        tensor = TensorMeta("t", [numel], "bf16")
        cases = {
            None: 8192.0,
            "fp4": numel * 0.5,
            "mxfp4": numel * 0.53125,
            "fp4_e2m1_g16": numel * 0.5625,
            "fp8": numel * 1.0,
            "bf16": numel * 2.0,
            "fp32": numel * 4.0,
        }
        for recipe, expected in cases.items():
            with self.subTest(recipe=recipe):
                probe = TensorMeta("t", [numel], "bf16", quant_recipe=recipe)
                self.assertEqual(probe.nbytes(), expected)

        self.assertEqual(TensorMeta("t", [numel], "fp32").nbytes(), numel * 4.0)
        self.assertEqual(TensorMeta("t", [numel], "fp8").nbytes(), numel * 1.0)

    def test_nbytes_explicit_override_and_unknown_dtype(self) -> None:
        tensor = TensorMeta("t", [100], "weird_dtype", bytes_per_elem=1.25)
        self.assertEqual(tensor.effective_bytes_per_elem(), 1.25)
        self.assertEqual(tensor.nbytes(), 125.0)
        # Unknown dtype without an override falls back to the bf16 default.
        self.assertEqual(TensorMeta("t", [10], "unknown").effective_bytes_per_elem(), 2.0)

    def test_float_bytes_are_exact_for_packed_formats(self) -> None:
        tensor = TensorMeta("t", [3], "fp4", quant_recipe="mxfp4")
        self.assertEqual(tensor.nbytes(), 3 * 0.53125)


class TestSpecialization(unittest.TestCase):
    def _symbolic_graph(self) -> SimGraph:
        node = SimNode(
            node_id="proj",
            op_type=OpType.GEMM,
            inputs=[TensorMeta("x", ["B", "S_new", "H"], "bf16")],
            weights=[TensorMeta("w", ["H", "H // TP"], "fp8")],
            outputs=[TensorMeta("y", ["B * S_new", "H"], "bf16")],
            compute_dtype="fp8",
        )
        return _graph([node], [], symbolic_dims={"TP": 8, "H": 4096})

    def test_specialization_binds_shapes_and_merges_dims(self) -> None:
        graph = self._symbolic_graph()
        specialized = graph.specialize({"B": 4, "S_new": 128})
        node = specialized.nodes[0]
        self.assertEqual(node.inputs[0].shape, [4, 128, 4096])
        self.assertEqual(node.weights[0].shape, [4096, 512])
        self.assertEqual(node.outputs[0].shape, [512, 4096])
        self.assertEqual(
            specialized.symbolic_dims,
            {"TP": 8, "H": 4096, "B": 4, "S_new": 128},
        )
        # Original graph is untouched.
        self.assertEqual(graph.nodes[0].inputs[0].shape, ["B", "S_new", "H"])
        self.assertEqual(graph.symbolic_dims, {"TP": 8, "H": 4096})
        self.assertEqual(specialized.validate(), [])

    def test_partial_specialization_keeps_unbound_dims_symbolic(self) -> None:
        specialized = self._symbolic_graph().specialize({"B": 2})
        node = specialized.nodes[0]
        self.assertEqual(node.inputs[0].shape, [2, "S_new", 4096])
        self.assertEqual(node.outputs[0].shape, ["B * S_new", 4096])
        self.assertEqual(specialized.symbolic_dims["B"], 2)

    def test_strict_specialization_rejects_unbound_symbols(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            self._symbolic_graph().specialize({"B": 2}, strict=True)
        message = str(ctx.exception)
        self.assertIn("S_new", message)

    def test_strict_specialization_passes_when_complete(self) -> None:
        specialized = self._symbolic_graph().specialize(
            {"B": 2, "S_new": 16}, strict=True
        )
        self.assertEqual(specialized.nodes[0].outputs[0].shape, [32, 4096])

    def test_invalid_expressions_and_division_by_zero_raise(self) -> None:
        bad_graphs = [
            _graph([_node("a", shape=["H / 0"])], []),
            _graph([_node("a", shape=["H ** 2"])], []),
            _graph([_node("a", shape=["H % 3"])], []),
        ]
        for graph in bad_graphs:
            with self.subTest(shape=graph.nodes[0].inputs[0].shape):
                with self.assertRaises(ValueError):
                    graph.specialize({"H": 8})

    def test_specialized_graph_is_an_independent_copy(self) -> None:
        graph = self._symbolic_graph()
        specialized = graph.specialize({"B": 2, "S_new": 8})
        specialized.nodes[0].inputs[0].shape.append(99)
        specialized.nodes.append(_node("extra"))
        self.assertEqual(graph.nodes[0].inputs[0].shape, ["B", "S_new", "H"])
        self.assertEqual([n.node_id for n in graph.nodes], ["proj"])

    def test_binding_validation(self) -> None:
        graph = self._symbolic_graph()
        for bad in ({"B": -1}, {"B": 2.0}, {"B": True}, {"": 2}, {3: 2}):
            with self.subTest(bad=bad):
                with self.assertRaises((ValueError, TypeError)):
                    graph.specialize(bad)  # type: ignore[arg-type]


class TestLayerGroupPhases(unittest.TestCase):
    def _phase_graph(self) -> SimGraph:
        groups = [
            LayerGroup("decoder_layer", repeat=20, stage="decoder"),
            LayerGroup(
                "draft_layer",
                repeat=20,
                stage="draft",
                active_in_phases=["decode"],
            ),
            LayerGroup(
                "vision_encoder",
                repeat=2,
                stage="encoder",
                active_in_phases=["prefill", "decode"],
            ),
        ]
        nodes = [
            _node("embed"),
            _node("dec", group="decoder_layer"),
            _node("draft", group="draft_layer"),
            _node("vision", group="vision_encoder"),
        ]
        return _graph(nodes, [], groups=groups)

    def test_nodes_for_phase_filters_generically(self) -> None:
        graph = self._phase_graph()
        prefill = [n.node_id for n in graph.nodes_for_phase("prefill")]
        decode = [n.node_id for n in graph.nodes_for_phase("decode")]
        self.assertEqual(prefill, ["embed", "dec", "vision"])
        self.assertEqual(decode, ["embed", "dec", "draft", "vision"])

        prefill_layers = sum(graph.effective_repeat(n) for n in graph.nodes_for_phase("prefill"))
        decode_layers = sum(graph.effective_repeat(n) for n in graph.nodes_for_phase("decode"))
        # Purely data-driven totals: 1 embed + 20 decoder + 2 vision vs.
        # 1 embed + 20 decoder + 20 draft + 2 vision.
        self.assertEqual(prefill_layers, 23)
        self.assertEqual(decode_layers, 43)

    def test_decoder_draft_prefill_vs_decode_counts(self) -> None:
        graph = _graph(
            [_node("dec", group="dec"), _node("draft", group="draft")],
            [],
            groups=[
                LayerGroup("dec", repeat=20, stage="decoder"),
                LayerGroup("draft", repeat=20, stage="draft", active_in_phases=["decode"]),
            ],
        )
        self.assertEqual(
            sum(graph.effective_repeat(n) for n in graph.nodes_for_phase("prefill")), 20
        )
        self.assertEqual(
            sum(graph.effective_repeat(n) for n in graph.nodes_for_phase("decode")), 40
        )

    def test_effective_repeat_and_group_map(self) -> None:
        graph = self._phase_graph()
        mapping = graph.get_layer_group_map()
        self.assertEqual(set(mapping), {"decoder_layer", "draft_layer", "vision_encoder"})
        self.assertEqual(graph.effective_repeat(graph.nodes[1]), 20)
        self.assertEqual(graph.effective_repeat(graph.nodes[0]), 1)
        orphan = _node("orphan", group="missing_group")
        with self.assertRaises(ValueError):
            graph.effective_repeat(orphan)

    def test_invalid_phase_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self._phase_graph().nodes_for_phase("training")


class TestExpandLayerGroups(unittest.TestCase):
    def _stack_graph(self) -> SimGraph:
        groups = [LayerGroup("block", repeat=3, stage="decoder")]
        nodes = [
            _node("embed"),
            _node("attn", group="block"),
            _node("mlp", group="block"),
            _node("head"),
        ]
        edges = [
            SimEdge("embed", "attn", tensor_name="x"),
            SimEdge("attn", "mlp", tensor_name="y"),
            SimEdge("mlp", "head", tensor_name="z"),
        ]
        return _graph(nodes, edges, groups=groups)

    def test_unfolds_nodes_edges_and_recurrence(self) -> None:
        expanded = self._stack_graph().expand_layer_groups()
        ids = {n.node_id for n in expanded.nodes}
        expected_ids = {
            "embed",
            "head",
            "attn__L0",
            "attn__L1",
            "attn__L2",
            "mlp__L0",
            "mlp__L1",
            "mlp__L2",
        }
        self.assertEqual(ids, expected_ids)
        self.assertEqual(expanded.layer_groups, [])
        self.assertTrue(all(n.layer_group_id is None for n in expanded.nodes))
        self.assertEqual(expanded.validate(), [])

        edge_pairs = {(e.src, e.dst) for e in expanded.edges}
        self.assertIn(("embed", "attn__L0"), edge_pairs)
        self.assertIn(("mlp__L2", "head"), edge_pairs)
        for i in range(3):
            self.assertIn((f"attn__L{i}", f"mlp__L{i}"), edge_pairs)
        for i in range(2):
            self.assertIn((f"mlp__L{i}", f"attn__L{i + 1}"), edge_pairs)
        self.assertEqual(expanded.edges[0].tensor_name, "x")

    def test_topological_order_of_expanded_graph(self) -> None:
        expanded = self._stack_graph().expand_layer_groups()
        order = [n.node_id for n in expanded.topological_order()]
        self.assertEqual(len(order), len(expanded.nodes))
        self.assertLess(order.index("embed"), order.index("attn__L0"))
        self.assertLess(order.index("mlp__L0"), order.index("attn__L1"))
        self.assertLess(order.index("mlp__L1"), order.index("attn__L2"))
        self.assertLess(order.index("mlp__L2"), order.index("head"))

    def test_cross_group_edges_attach_last_to_first(self) -> None:
        groups = [
            LayerGroup("stage_a", repeat=2, stage="encoder"),
            LayerGroup("stage_b", repeat=2, stage="decoder"),
        ]
        nodes = [
            _node("entry"),
            _node("a", group="stage_a"),
            _node("b", group="stage_b"),
            _node("exit"),
        ]
        edges = [
            SimEdge("entry", "a"),
            SimEdge("a", "b"),
            SimEdge("b", "exit"),
        ]
        expanded = _graph(nodes, edges, groups=groups).expand_layer_groups()
        pairs = {(e.src, e.dst) for e in expanded.edges}
        self.assertIn(("entry", "a__L0"), pairs)
        self.assertIn(("a__L1", "b__L0"), pairs)
        self.assertIn(("b__L1", "exit"), pairs)
        self.assertIn(("a__L0", "a__L1"), pairs)
        self.assertIn(("b__L0", "b__L1"), pairs)
        self.assertEqual(expanded.validate(), [])
        self.assertEqual(len(expanded.topological_order()), len(expanded.nodes))

    def test_single_node_group_chains_copies(self) -> None:
        groups = [LayerGroup("solo", repeat=2, stage="custom")]
        nodes = [_node("entry"), _node("solo", group="solo"), _node("exit")]
        edges = [SimEdge("entry", "solo"), SimEdge("solo", "exit")]
        expanded = _graph(nodes, edges, groups=groups).expand_layer_groups()
        pairs = {(e.src, e.dst) for e in expanded.edges}
        self.assertIn(("entry", "solo__L0"), pairs)
        self.assertIn(("solo__L0", "solo__L1"), pairs)
        self.assertIn(("solo__L1", "exit"), pairs)
        self.assertEqual(expanded.validate(), [])

    def test_repeat_one_and_no_groups_are_identity(self) -> None:
        graphs = [
            _graph([_node("a"), _node("b")], [SimEdge("a", "b")]),
            _graph(
                [_node("a", group="one")],
                [],
                groups=[LayerGroup("one", repeat=1, stage="custom")],
            ),
        ]
        first = graphs[0].expand_layer_groups()
        self.assertEqual([n.node_id for n in first.nodes], ["a", "b"])
        self.assertEqual([(e.src, e.dst) for e in first.edges], [("a", "b")])
        second = graphs[1].expand_layer_groups()
        # Grouped nodes are always explicitly numbered, even when repeat == 1.
        self.assertEqual([n.node_id for n in second.nodes], ["a__L0"])
        self.assertEqual(second.layer_groups, [])

    def test_expansion_is_a_copy(self) -> None:
        graph = self._stack_graph()
        expanded = graph.expand_layer_groups()
        expanded.nodes[0].node_id = "mutated"
        self.assertIn("embed", {n.node_id for n in graph.nodes})

    def test_node_id_collision_is_rejected(self) -> None:
        groups = [LayerGroup("block", repeat=2, stage="decoder")]
        nodes = [_node("attn", group="block"), _node("attn__L0")]
        with self.assertRaises(ValueError):
            _graph(nodes, [], groups=groups).expand_layer_groups()

    def test_unknown_group_rejected(self) -> None:
        nodes = [_node("a", group="ghost")]
        with self.assertRaises(ValueError):
            _graph(nodes, []).expand_layer_groups()


class TestTopologicalOrder(unittest.TestCase):
    def test_chain_order(self) -> None:
        nodes = [_node("a"), _node("b"), _node("c")]
        edges = [SimEdge("a", "b"), SimEdge("b", "c")]
        order = [n.node_id for n in _graph(nodes, edges).topological_order()]
        self.assertEqual(order, ["a", "b", "c"])

    def test_deterministic_tie_breaking_by_declaration_order(self) -> None:
        nodes = [_node("a"), _node("b"), _node("c"), _node("d")]
        edges = [
            SimEdge("a", "c"),
            SimEdge("a", "b"),
            SimEdge("b", "d"),
            SimEdge("c", "d"),
        ]
        graph = _graph(nodes, edges)
        order = [n.node_id for n in graph.topological_order()]
        self.assertEqual(order, ["a", "b", "c", "d"])
        self.assertEqual(order, [n.node_id for n in graph.topological_order()])

    def test_cycle_raises(self) -> None:
        nodes = [_node("a"), _node("b")]
        edges = [SimEdge("a", "b"), SimEdge("b", "a")]
        with self.assertRaises(ValueError):
            _graph(nodes, edges).topological_order()

    def test_dangling_edge_raises(self) -> None:
        nodes = [_node("a")]
        edges = [SimEdge("a", "missing")]
        with self.assertRaises(ValueError):
            _graph(nodes, edges).topological_order()

    def test_duplicate_node_id_raises(self) -> None:
        with self.assertRaises(ValueError):
            _graph([_node("a"), _node("a")], []).topological_order()


class TestBackwardCompatibilityAndBoundaries(unittest.TestCase):
    def test_roundtrip_preserves_symbolic_graph(self) -> None:
        graph = _graph(
            [_node("a", group="block", shape=["B", "S_new"])],
            [],
            groups=[LayerGroup("block", repeat=4, stage="decoder")],
            symbolic_dims={"B": "batch", "S_new": "new_tokens"},
        )
        rebuilt = SimGraph.from_dict(graph.to_dict())
        self.assertEqual(rebuilt.to_dict(), graph.to_dict())
        self.assertEqual(rebuilt.validate(), [])
        self.assertEqual(rebuilt.layer_groups[0].repeat, 4)

    def test_dict_conforms_to_json_schema_when_jsonschema_present(self) -> None:
        try:
            import jsonschema
        except ImportError:  # pragma: no cover - optional dev dependency
            self.skipTest("jsonschema not installed")
        import json

        schema = json.loads((ROOT / "schemas" / "simgraph.schema.json").read_text("utf-8"))
        graph = _graph(
            [_node("a", group="block", shape=["B", "S_new"])],
            [],
            groups=[LayerGroup("block", repeat=2, stage="decoder")],
        )
        jsonschema.validate(graph.to_dict(), schema)
        jsonschema.validate(graph.specialize({"B": 2, "S_new": 4}).to_dict(), schema)
        jsonschema.validate(graph.expand_layer_groups().to_dict(), schema)

    def test_core_ir_never_imports_torch(self) -> None:
        code = (
            "import sys\n"
            "import roofsim.ir\n"
            "from roofsim.ir import SimGraph, TensorMeta\n"
            "assert 'torch' not in sys.modules, 'torch was imported by core IR'\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC)
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
