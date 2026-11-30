"""Torch-free tests for the CanonicalOpRegistry, built-in rule tables, and layer folding (M2-01)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from roofsim.frontends.layer_folding import (  # noqa: E402
    find_repeated_blocks,
    fold_repeated_blocks,
    node_signature,
)
from roofsim.frontends.op_registry import (  # noqa: E402
    CanonicalOpRegistry,
    OpMappingRule,
    default_registry,
)
from roofsim.ir.simgraph import OpType, SimEdge, SimGraph, SimNode, TensorMeta  # noqa: E402


class RegistryPrecedenceTest(unittest.TestCase):
    def test_exact_beats_glob_and_regex(self) -> None:
        reg = CanonicalOpRegistry()
        reg.register(OpMappingRule("x::.*", OpType.CUSTOM, match="regex"))
        reg.register(OpMappingRule("x::*", OpType.ELEMENTWISE, match="glob"))
        reg.register(OpMappingRule("x::mm", OpType.GEMM))
        self.assertEqual(reg.resolve("x::mm").canonical_op, OpType.GEMM)
        self.assertEqual(reg.resolve("x::other").canonical_op, OpType.ELEMENTWISE)

    def test_longest_glob_wins_regardless_of_order(self) -> None:
        for order in ([0, 1], [1, 0]):
            rules = [
                OpMappingRule("dg::*", OpType.GEMM, match="glob"),
                OpMappingRule("dg::*grouped*", OpType.GROUPED_GEMM, match="glob"),
            ]
            reg = CanonicalOpRegistry([rules[i] for i in order])
            self.assertEqual(reg.resolve("dg::m_grouped_fp8").canonical_op, OpType.GROUPED_GEMM)
            self.assertEqual(reg.resolve("dg::fp8_gemm").canonical_op, OpType.GEMM)

    def test_glob_beats_regex(self) -> None:
        reg = CanonicalOpRegistry()
        reg.register(OpMappingRule("aten::*_", OpType.ELEMENTWISE, match="glob"))
        reg.register(OpMappingRule(r"aten::\w+", OpType.ACTIVATION, match="regex"))
        self.assertEqual(reg.resolve("aten::foo_").canonical_op, OpType.ELEMENTWISE)
        self.assertEqual(reg.resolve("aten::foo").canonical_op, OpType.ACTIVATION)

    def test_regex_ties_broken_by_latest_registration(self) -> None:
        reg = CanonicalOpRegistry()
        reg.register(OpMappingRule(r"a::.*", OpType.GEMM, match="regex"))
        reg.register(OpMappingRule(r"a::f.*", OpType.NORM, match="regex"))
        self.assertEqual(reg.resolve("a::foo").canonical_op, OpType.NORM)
        self.assertEqual(reg.resolve("a::bar").canonical_op, OpType.GEMM)

    def test_equal_globs_latest_registration_wins(self) -> None:
        reg = CanonicalOpRegistry()
        reg.register(OpMappingRule("a::*x", OpType.GEMM, match="glob"))
        reg.register(OpMappingRule("a::x*", OpType.NORM, match="glob"))
        self.assertEqual(reg.resolve("a::xx").canonical_op, OpType.NORM)

    def test_same_pattern_overrides(self) -> None:
        reg = CanonicalOpRegistry()
        reg.register(OpMappingRule("a::op", OpType.GEMM))
        reg.register(OpMappingRule("a::op", OpType.NORM, framework="user"))
        self.assertEqual(len(reg), 1)
        rule = reg.resolve("a::op")
        self.assertEqual((rule.canonical_op, rule.framework), (OpType.NORM, "user"))

    def test_override_invalidates_cache(self) -> None:
        reg = CanonicalOpRegistry([OpMappingRule("a::*", OpType.GEMM, match="glob")])
        self.assertEqual(reg.resolve("a::b").canonical_op, OpType.GEMM)
        reg.register(OpMappingRule("a::b", OpType.NORM))
        self.assertEqual(reg.resolve("a::b").canonical_op, OpType.NORM)

    def test_regex_is_fullmatch_and_glob_case_sensitive(self) -> None:
        reg = CanonicalOpRegistry([
            OpMappingRule("a::mm", OpType.GEMM, match="regex"),
            OpMappingRule("B::*", OpType.NORM, match="glob"),
        ])
        self.assertIsNone(reg.resolve("a::mmx"))
        self.assertIsNone(reg.resolve("b::x"))
        self.assertEqual(reg.resolve("B::x").canonical_op, OpType.NORM)

    def test_candidate_names_exact_tier_first(self) -> None:
        reg = CanonicalOpRegistry([
            OpMappingRule("aten::*", OpType.CUSTOM, match="glob"),
            OpMappingRule("aten::add", OpType.ELEMENTWISE),
        ])
        rule = reg.resolve(["aten::add.Tensor", "aten::add"])
        self.assertEqual(rule.canonical_op, OpType.ELEMENTWISE)

    def test_unmatched_returns_none(self) -> None:
        self.assertIsNone(CanonicalOpRegistry().resolve("nope::x"))
        self.assertNotIn("nope::x", default_registry())


class RuleValidationTest(unittest.TestCase):
    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            OpMappingRule("a", "not_an_op")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            OpMappingRule("a", OpType.GEMM, match="fuzzy")
        with self.assertRaises(ValueError):
            OpMappingRule("a[", OpType.GEMM, match="regex")
        with self.assertRaises(ValueError):
            OpMappingRule("", OpType.GEMM)
        with self.assertRaises(TypeError):
            CanonicalOpRegistry().register("aten::mm")  # type: ignore[arg-type]

    def test_string_canonical_op_coerced(self) -> None:
        self.assertIs(OpMappingRule("a", "gemm").canonical_op, OpType.GEMM)  # type: ignore[arg-type]


class JsonRuleLoadingTest(unittest.TestCase):
    DOC = {
        "framework": "my_fw",
        "rules": [
            {"pattern": "myops::fused_qkv", "canonical_op": "gemm",
             "default_attributes": {"fused": "qkv"}},
            {"pattern": "myops::*_attn", "match": "glob", "canonical_op": "attention"},
            {"pattern": r"myops::view_\d+", "match": "regex", "skip": True},
            {"pattern": "myops::router", "canonical_op": "moe_router", "framework": "override"},
        ],
    }

    def test_load_dict_and_file(self) -> None:
        reg = CanonicalOpRegistry()
        self.assertEqual(reg.load_rules(self.DOC), 4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rules.json"
            path.write_text(json.dumps(self.DOC), encoding="utf-8")
            from_file = CanonicalOpRegistry.from_rules(path)
            from_str = CanonicalOpRegistry.from_rules(str(path))
        for r in (reg, from_file, from_str):
            qkv = r.resolve("myops::fused_qkv")
            self.assertEqual(qkv.canonical_op, OpType.GEMM)
            self.assertEqual(qkv.default_attributes, {"fused": "qkv"})
            self.assertEqual(qkv.framework, "my_fw")
            self.assertEqual(r.resolve("myops::paged_attn").canonical_op, OpType.ATTENTION)
            self.assertTrue(r.resolve("myops::view_12").skip)
            self.assertEqual(r.resolve("myops::router").framework, "override")

    def test_load_list(self) -> None:
        reg = CanonicalOpRegistry()
        reg.load_rules([{"pattern": "a::b", "canonical_op": "norm"}])
        self.assertEqual(reg.resolve("a::b").framework, "custom")

    def test_json_rules_override_builtins(self) -> None:
        reg = default_registry()
        self.assertEqual(reg.resolve("aten::linear").canonical_op, OpType.GEMM)
        reg.load_rules([{"pattern": "aten::linear", "canonical_op": "lm_head"}])
        self.assertEqual(reg.resolve("aten::linear").canonical_op, OpType.LM_HEAD)

    def test_round_trip_to_dict(self) -> None:
        reg = CanonicalOpRegistry.from_rules(self.DOC)
        again = CanonicalOpRegistry.from_rules([r.to_dict() for r in reg.rules])
        self.assertEqual([r.to_dict() for r in reg.rules], [r.to_dict() for r in again.rules])

    def test_negative_cases_leave_registry_untouched(self) -> None:
        bad_docs = [
            [{"pattern": "a::b", "canonical_op": "warp_drive"}],
            [{"pattern": "a::b", "canonical_op": "gemm", "match": "fuzzy"}],
            [{"pattern": "a::(", "canonical_op": "gemm", "match": "regex"}],
            [{"canonical_op": "gemm"}],
            [{"pattern": "a::b"}],
            [{"pattern": "a::b", "canonical_op": "gemm", "unexpected": 1}],
            [{"pattern": "a::b", "canonical_op": "gemm", "skip": "yes"}],
            [{"pattern": "a::b", "canonical_op": "gemm", "default_attributes": [1]}],
            {"framework": "x"},
            ["not-an-object"],
            42,
        ]
        for doc in bad_docs:
            reg = CanonicalOpRegistry([OpMappingRule("keep::me", OpType.GEMM)])
            with self.subTest(doc=doc), self.assertRaises(ValueError):
                reg.load_rules(
                    [{"pattern": "ok::first", "canonical_op": "gemm"}, *doc]
                    if isinstance(doc, list) else doc  # type: ignore[arg-type]
                )
            self.assertEqual(reg.list_rules(), ["keep::me"])

    def test_sample_rule_file_loads(self) -> None:
        reg = default_registry()
        n = reg.load_rules(ROOT / "configs" / "op_rules" / "example_custom_ops.json")
        self.assertEqual(n, 4)
        self.assertEqual(reg.resolve("my_kernels::dispatch_tokens").canonical_op, OpType.COLLECTIVE)
        self.assertEqual(reg.resolve("my_kernels::paged_attention_v3").canonical_op, OpType.ATTENTION)
        self.assertTrue(reg.resolve("my_kernels::debug_dump").skip)

    def test_invalid_json_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ValueError):  # json.JSONDecodeError is a ValueError
                CanonicalOpRegistry().load_rules(path)


class BuiltinTablesTest(unittest.TestCase):
    def test_each_table_is_separately_loadable(self) -> None:
        for name in ("aten", "vllm", "sglang"):
            reg = CanonicalOpRegistry().load_builtin(name)
            self.assertGreater(len(reg), 0)
            self.assertEqual({r.framework for r in reg.rules}, {name})
        with self.assertRaises(ValueError):
            CanonicalOpRegistry().load_builtin("tensorflow")
        aten_only = default_registry(["aten"])
        self.assertIsNone(aten_only.resolve("vllm::unified_attention"))

    def test_expected_mappings(self) -> None:
        reg = default_registry()
        expected = {
            "aten::linear": OpType.GEMM,
            "aten::matmul": OpType.GEMM,
            "aten::bmm": OpType.GEMM,
            "aten::einsum": OpType.GEMM,
            "aten::scaled_dot_product_attention": OpType.ATTENTION,
            "aten::layer_norm": OpType.NORM,
            "aten::rms_norm": OpType.NORM,
            "my_ext::fused_add_rms_norm_v2": OpType.NORM,
            "aten::silu": OpType.ACTIVATION,
            "aten::gelu": OpType.ACTIVATION,
            "aten::relu": OpType.ACTIVATION,
            "aten::softmax": OpType.ACTIVATION,
            "aten::sigmoid": OpType.ACTIVATION,
            "aten::add": OpType.ELEMENTWISE,
            "aten::mul": OpType.ELEMENTWISE,
            "aten::some_new_inplace_": OpType.ELEMENTWISE,
            "aten::embedding": OpType.EMBEDDING,
            "aten::topk": OpType.SPARSE_INDEXER,
            "aten::gather": OpType.SPARSE_INDEXER,
            "aten::index_select": OpType.SPARSE_INDEXER,
            "vllm::unified_attention_with_output": OpType.ATTENTION,
            "vllm::some_future_attention_op": OpType.ATTENTION,
            "vllm::all_reduce": OpType.COLLECTIVE,
            "sglang::fused_add_rmsnorm": OpType.NORM,
            "sglang::silu_and_mul": OpType.ACTIVATION,
            "sglang::inplace_all_reduce": OpType.COLLECTIVE,
            "deep_gemm::fp8_gemm_nt": OpType.GEMM,
            "deep_gemm::m_grouped_fp8_gemm_nt_masked": OpType.GROUPED_GEMM,
        }
        for name, op in expected.items():
            with self.subTest(name=name):
                rule = reg.resolve(name)
                self.assertIsNotNone(rule)
                self.assertFalse(rule.skip)
                self.assertEqual(rule.canonical_op, op)

    def test_shape_only_ops_are_skipped(self) -> None:
        reg = default_registry()
        for name in ("aten::reshape", "aten::view", "aten::permute", "aten::transpose",
                     "aten::getitem", "aten::contiguous", "aten::split", "aten::sym_size",
                     "builtins::getattr"):
            with self.subTest(name=name):
                self.assertTrue(reg.resolve(name).skip)

    def test_default_registry_is_independent_copy(self) -> None:
        a = default_registry()
        a.register(OpMappingRule("aten::linear", OpType.NORM))
        self.assertEqual(default_registry().resolve("aten::linear").canonical_op, OpType.GEMM)
        b = a.copy()
        b.register(OpMappingRule("aten::linear", OpType.GEMM))
        self.assertEqual(a.resolve("aten::linear").canonical_op, OpType.NORM)


# --------------------------------------------------------------------------- #
# Layer folding (pure stdlib)                                                  #
# --------------------------------------------------------------------------- #
def _t(name: str, shape: list[int | str], dtype: str = "bf16") -> TensorMeta:
    return TensorMeta(name=name, shape=shape, dtype=dtype)


def _block_graph(n_layers: int, *, perturb_layer: int | None = None) -> SimGraph:
    """embedding -> N x [norm, gemm, attention, gemm, add] -> norm -> gemm."""
    nodes = [SimNode("emb", OpType.EMBEDDING, inputs=[_t("ids", ["B"], "int32")],
                     weights=[_t("we", [100, 8])], outputs=[_t("h", ["B", 8])])]
    edges: list[SimEdge] = []
    prev = "emb"
    for i in range(n_layers):
        hidden = 16 if i == perturb_layer else 8
        ids = [f"norm{i}", f"qkv{i}", f"attn{i}", f"o{i}", f"add{i}"]
        nodes += [
            SimNode(ids[0], OpType.NORM, inputs=[_t("x", ["B", 8])], weights=[_t("w", [8])],
                    outputs=[_t("y", ["B", 8])]),
            SimNode(ids[1], OpType.GEMM, inputs=[_t("x", ["B", 8])],
                    weights=[_t("w", [8, 3 * hidden])], outputs=[_t("y", ["B", 3 * hidden])]),
            SimNode(ids[2], OpType.ATTENTION, inputs=[_t("x", ["B", 3 * hidden])],
                    outputs=[_t("y", ["B", 8])]),
            SimNode(ids[3], OpType.GEMM, inputs=[_t("x", ["B", 8])], weights=[_t("w", [8, 8])],
                    outputs=[_t("y", ["B", 8])]),
            SimNode(ids[4], OpType.ELEMENTWISE, inputs=[_t("a", ["B", 8]), _t("b", ["B", 8])],
                    outputs=[_t("y", ["B", 8])]),
        ]
        edges += [SimEdge(prev, ids[0]), SimEdge(ids[0], ids[1]), SimEdge(ids[1], ids[2]),
                  SimEdge(ids[2], ids[3]), SimEdge(ids[3], ids[4]), SimEdge(prev, ids[4])]
        prev = ids[4]
    nodes += [
        SimNode("fnorm", OpType.NORM, inputs=[_t("x", ["B", 8])], weights=[_t("w", [8])],
                outputs=[_t("y", ["B", 8])]),
        SimNode("head", OpType.GEMM, inputs=[_t("x", ["B", 8])], weights=[_t("w", [8, 100])],
                outputs=[_t("y", ["B", 100])]),
    ]
    edges += [SimEdge(prev, "fnorm"), SimEdge("fnorm", "head")]
    return SimGraph(graph_id="blocks", nodes=nodes, edges=edges)


def _multiset(graph: SimGraph) -> Counter[str]:
    return Counter(n.op_type.value for n in graph.nodes)


def _weight_bytes(graph: SimGraph) -> float:
    return sum(w.nbytes({"B": 1}) for n in graph.nodes for w in n.weights)


class LayerFoldingTest(unittest.TestCase):
    def test_signature_ignores_names(self) -> None:
        a = SimNode("a", OpType.GEMM, inputs=[_t("x", ["B", 8])], outputs=[_t("y", ["B", 8])], name="l0.q")
        b = SimNode("b", OpType.GEMM, inputs=[_t("u", ["B", 8])], outputs=[_t("v", ["B", 8])], name="l9.q")
        self.assertEqual(node_signature(a), node_signature(b))
        b.outputs[0].shape = ["B", 9]
        self.assertNotEqual(node_signature(a), node_signature(b))

    def test_fold_and_expand_parity(self) -> None:
        for n in (2, 3, 6):
            with self.subTest(layers=n):
                flat = _block_graph(n)
                folded = fold_repeated_blocks(flat)
                self.assertEqual(folded.validate(), [])
                self.assertEqual(len(folded.layer_groups), 1)
                self.assertEqual(folded.layer_groups[0].repeat, n)
                self.assertEqual(len(folded.nodes), 1 + 5 + 2)
                expanded = folded.expand_layer_groups()
                self.assertEqual(_multiset(expanded), _multiset(flat))
                self.assertEqual(_weight_bytes(expanded), _weight_bytes(flat))
                reloaded = SimGraph.from_dict(json.loads(folded.to_json()))
                self.assertEqual(reloaded.to_dict(), folded.to_dict())

    def test_structurally_different_layer_breaks_run(self) -> None:
        flat = _block_graph(5, perturb_layer=2)
        folded = fold_repeated_blocks(flat)
        repeats = sorted(g.repeat for g in folded.layer_groups)
        self.assertEqual(repeats, [2, 2])
        expanded = folded.expand_layer_groups()
        self.assertEqual(_multiset(expanded), _multiset(flat))
        self.assertEqual(_weight_bytes(expanded), _weight_bytes(flat))

    def test_no_repetition_no_fold(self) -> None:
        flat = _block_graph(1)
        self.assertEqual(find_repeated_blocks(flat), [])
        self.assertEqual(fold_repeated_blocks(flat).to_dict(), flat.to_dict())

    def test_skip_connection_across_copies_rejected(self) -> None:
        flat = _block_graph(3)
        # layer-2 residual reads layer-0 output: copies are no longer a clean chain.
        flat.edges.append(SimEdge("add0", "add2"))
        folded = fold_repeated_blocks(flat)
        for g in folded.layer_groups:
            self.assertLess(g.repeat, 3)
        self.assertEqual(_multiset(folded.expand_layer_groups()), _multiset(flat))

    def test_invalid_parameters(self) -> None:
        with self.assertRaises(ValueError):
            find_repeated_blocks(_block_graph(2), min_repeat=1)

    def test_alignment_prefers_narrowest_layer_interface(self) -> None:
        """A pre-stack add that looks like the residual add stays outside the template (#58).

        ``patch + pos`` before the first layer is structurally equal to every
        layer's residual add, so the block could start at it (two values cross
        each copy boundary: the branch output and the stream) or at the norm
        (only the residual stream crosses).  The narrower interface wins.
        """
        for n in (2, 3, 4):
            with self.subTest(layers=n):
                flat = _block_graph(n)
                flat.nodes.insert(1, SimNode("pos", OpType.EMBEDDING, inputs=[_t("pid", ["B"], "int32")],
                                             weights=[_t("wp", [64, 8])], outputs=[_t("p", ["B", 8])]))
                flat.nodes.insert(2, SimNode("padd", OpType.ELEMENTWISE, inputs=[_t("a", ["B", 8]), _t("b", ["B", 8])],
                                             outputs=[_t("y", ["B", 8])]))
                flat.edges = [e for e in flat.edges if e.src != "emb"]
                flat.edges += [SimEdge("emb", "padd"), SimEdge("pos", "padd"), SimEdge("padd", "norm0"),
                               SimEdge("padd", "add0")]
                self.assertEqual(flat.validate(), [])
                folded = fold_repeated_blocks(flat)
                self.assertEqual([g.repeat for g in folded.layer_groups], [n])
                grouped = {nd.node_id for nd in folded.nodes if nd.layer_group_id}
                self.assertEqual(grouped, {"norm0", "qkv0", "attn0", "o0", "add0"})
                self.assertEqual(_multiset(folded.expand_layer_groups()), _multiset(flat))


class TorchFreeImportTest(unittest.TestCase):
    def test_frontends_import_without_torch(self) -> None:
        code = (
            "import sys\n"
            "import roofsim, roofsim.frontends, roofsim.frontends.op_registry\n"
            "import roofsim.frontends.fx_capture, roofsim.frontends.runtime_hook\n"
            "assert sys.modules.get('torch') is None, 'torch was imported'\n"
            "print('ok')\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("ok", proc.stdout)

    def test_missing_torch_error_message(self) -> None:
        code = (
            "import sys\n"
            "sys.modules['torch'] = None  # simulate an environment without torch\n"
            "from roofsim.frontends import capture_fx_to_simgraph\n"
            "try:\n"
            "    capture_fx_to_simgraph(object(), ())\n"
            "except ImportError as exc:\n"
            "    print('IMPORT_ERROR', exc)\n"
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("IMPORT_ERROR", proc.stdout)
        self.assertIn("pip install roofsim[fx]", proc.stdout)


if __name__ == "__main__":
    unittest.main()
