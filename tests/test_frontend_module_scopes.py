"""Torch-free unit tests for module-scope collapsing, new rule tables and the model-suite manifest (Issue #34)."""

from __future__ import annotations

import copy
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "src"), str(ROOT / "tests"), str(ROOT / "tests" / "model_suite")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from roofsim.frontends.attribute_extractors import (  # noqa: E402
    _capture_attention_attrs,
    _conv_attrs,
    _experts_attrs,
    _lm_head_attrs,
    _product_expr,
    _router_attrs,
)
from roofsim.frontends.module_scopes import (  # noqa: E402
    ScopeEntry,
    StackFrame,
    assign_scopes,
    look_through,
    module_candidates,
    parse_module_stack,
    peel_prologue,
    plan_collapse,
)
from roofsim.frontends.op_registry import CanonicalOpRegistry, OpMappingRule, default_registry  # noqa: E402
from roofsim.ir.simgraph import OpType, SimEdge, SimGraph, SimNode, TensorMeta  # noqa: E402

NORM = "pkg.layers.RMSNorm"
ROPE = "pkg.layers.Rope"
BLOCK = "pkg.model.Block"


def _frame(key: str, cls: str) -> StackFrame:
    return StackFrame(key=key, path=key, qualname=cls)


def _resolver(*classes: str):
    reg = CanonicalOpRegistry([OpMappingRule(f"module::{c}", OpType.NORM) for c in classes])

    def resolve(cands: list[str]):
        rule = reg.resolve(cands)
        return rule if rule is not None and rule.is_module_rule else None

    return resolve


class ModuleStackParsingTest(unittest.TestCase):
    def test_parse_string_and_type_classes(self) -> None:
        stack = {
            "L__self__": ("", "pkg.Model"),
            "L__self__norm": ("norm", OpMappingRule),  # a type: qualified from __module__
            "bad": "not-a-pair",
        }
        frames = parse_module_stack(stack)
        self.assertEqual([f.path for f in frames], ["", "norm"])
        self.assertEqual(frames[1].qualname, "roofsim.frontends.op_registry.OpMappingRule")
        self.assertEqual(parse_module_stack(None), ())

    def test_module_candidates(self) -> None:
        self.assertEqual(module_candidates("a.b.RMSNorm"), ["module::a.b.RMSNorm", "module::RMSNorm"])
        self.assertEqual(module_candidates("RMSNorm"), ["module::RMSNorm"])


class AssignScopesTest(unittest.TestCase):
    def test_outermost_matching_frame_wins(self) -> None:
        outer, inner = _frame("blk", BLOCK), _frame("blk.norm", NORM)
        entries = [ScopeEntry("a", (outer, inner)), ScopeEntry("b", (outer,))]
        scopes = assign_scopes(entries, _resolver(BLOCK, NORM))
        self.assertEqual(list(scopes), ["blk"])
        self.assertEqual(scopes["blk"].members, ["a", "b"])
        scopes = assign_scopes(entries, _resolver(NORM))
        self.assertEqual(list(scopes), ["blk.norm"])
        self.assertEqual(scopes["blk.norm"].members, ["a"])

    def test_ineligible_entries_never_join(self) -> None:
        f = _frame("n", NORM)
        scopes = assign_scopes([ScopeEntry("a", (f,)), ScopeEntry("b", (f,), eligible=False)], _resolver(NORM))
        self.assertEqual(scopes["n"].members, ["a"])

    def test_separate_calls_of_shared_module_are_separate_scopes(self) -> None:
        entries = [ScopeEntry("a", (_frame("rope", ROPE),)), ScopeEntry("b", (_frame("rope@1", ROPE),))]
        self.assertEqual(sorted(assign_scopes(entries, _resolver(ROPE))), ["rope", "rope@1"])


class PlanCollapseTest(unittest.TestCase):
    def test_contiguous_scope_collapses_in_order(self) -> None:
        n = _frame("n", NORM)
        entries = [
            ScopeEntry("x"),
            ScopeEntry("a", (n,), uses=("x",)),
            ScopeEntry("b", (n,), uses=("a",)),
            ScopeEntry("y", uses=("b",)),
        ]
        plan = plan_collapse(entries, _resolver(NORM))
        self.assertEqual(plan.order, ["x", ("scope", "n"), "y"])
        self.assertEqual(plan.warnings, [])

    def test_cycle_creating_scope_is_rejected(self) -> None:
        # a (scope) -> z (outside) -> b (scope): collapsing a+b would be a cycle.
        n = _frame("n", NORM)
        entries = [ScopeEntry("a", (n,)), ScopeEntry("z", uses=("a",)), ScopeEntry("b", (n,), uses=("z",))]
        plan = plan_collapse(entries, _resolver(NORM))
        self.assertEqual(plan.scopes, {})
        self.assertEqual(plan.order, ["a", "z", "b"])
        self.assertTrue(any("would create a cycle" in w for w in plan.warnings))

    def test_interleaved_independent_node_is_fine(self) -> None:
        n = _frame("n", NORM)
        entries = [ScopeEntry("a", (n,)), ScopeEntry("z"), ScopeEntry("b", (n,), uses=("a",)),
                   ScopeEntry("y", uses=("z", "b"))]
        plan = plan_collapse(entries, _resolver(NORM))
        self.assertIn(("scope", "n"), plan.order)
        self.assertLess(plan.order.index(("scope", "n")), plan.order.index("y"))


class PeelPrologueTest(unittest.TestCase):
    MEMBERS = ["cast_x", "add", "add_bf16", "pow", "mean", "rsqrt", "mul", "mul_w"]
    USES = {
        "add": ["cast_x"], "add_bf16": ["add"], "pow": ["add"], "mean": ["pow"],
        "rsqrt": ["mean"], "mul": ["add", "rsqrt"], "mul_w": ["mul"],
    }

    def test_residual_add_is_peeled_with_its_cast(self) -> None:
        act = {"cast_x": ["x"], "add": ["residual"]}
        prologue, rest = peel_prologue(self.MEMBERS, self.USES, act, {"add_bf16": "add"})
        self.assertEqual(prologue, ["cast_x", "add", "add_bf16"])
        self.assertEqual(rest, ["pow", "mean", "rsqrt", "mul", "mul_w"])

    def test_single_input_scope_is_not_split(self) -> None:
        self.assertEqual(peel_prologue(self.MEMBERS, self.USES, {"cast_x": ["x"]}), ([], self.MEMBERS))

    def test_join_at_last_member_is_not_split(self) -> None:
        members, uses = ["a", "b"], {"b": ["a"]}
        self.assertEqual(peel_prologue(members, uses, {"a": ["x"], "b": ["y"]}), ([], members))

    def test_look_through_follows_cast_chains(self) -> None:
        self.assertEqual(look_through("c", {"c": "b", "b": "a"}), "a")
        self.assertEqual(look_through("a", {"a": "b", "b": "a"}), "b")  # cycles terminate


class _Ctx:
    def __init__(self, inputs=(), weights=(), outputs=(), args=()):
        self.inputs, self.weights, self.outputs, self.args = list(inputs), list(weights), list(outputs), list(args)
        self.kwargs, self.base_name = {}, ""


def _t(name: str, shape: list, dtype: str = "bf16") -> TensorMeta:
    return TensorMeta(name=name, shape=shape, dtype=dtype)


class ExtractorTest(unittest.TestCase):
    def test_capture_attention_attrs_gqa_and_window(self) -> None:
        args = [None] * 7 + [8, 2, 32, 32, "gqa", 512]
        attrs = _capture_attention_attrs(_Ctx(args=args))
        self.assertEqual(attrs, {"num_q_heads": 8, "num_kv_heads": 2, "head_dim": 32, "v_head_dim": 32,
                                 "attention_kind": "gqa", "window_size": 512})
        args[-1] = -1
        self.assertNotIn("window_size", _capture_attention_attrs(_Ctx(args=args)))

    def test_capture_attention_attrs_mla_uses_latent_width(self) -> None:
        attrs = _capture_attention_attrs(_Ctx(args=[None] * 7 + [16, 1, 576, 512, "mla", -1]))
        self.assertEqual(attrs["kv_lora_rank"], 512)
        self.assertEqual(attrs["qk_rope_head_dim"], 64)
        self.assertNotIn("head_dim", attrs)

    def test_router_attrs(self) -> None:
        ctx = _Ctx(inputs=[_t("h", ["M", 256]), _t("logits", ["M", 64], "fp32")],
                   outputs=[_t("w", ["M", 6], "fp32"), _t("ids", ["M", 6], "int32")])
        self.assertEqual(_router_attrs(ctx), {"top_k": 6, "n_routed_experts": 64})

    def test_experts_attrs_count_only_routed_experts(self) -> None:
        ctx = _Ctx(inputs=[_t("h", ["M", 256]), _t("ids", ["M", 2], "int32"), _t("w", ["M", 2], "fp32")],
                   weights=[_t("w13", [8, 256, 256]), _t("w2", [8, 256, 128])])
        attrs = _experts_attrs(ctx)
        self.assertEqual(attrs["n_experts"], 8)
        self.assertEqual(attrs["top_k"], 2)
        # 2 * tokens * top_k * (per-expert numel): (256*256 + 256*128) per expert.
        self.assertEqual(attrs["flops"], f"{2 * 2 * (256 * 256 + 256 * 128)}*(M)")

    def test_lm_head_flops_follow_projected_rows(self) -> None:
        ctx = _Ctx(inputs=[_t("h", ["B", 256])], weights=[_t("w", [1024, 256])], outputs=[_t("l", ["B", 1024])])
        self.assertEqual(_lm_head_attrs(ctx), {"flops": f"{2 * 256 * 1024}*(B)"})
        tied = _Ctx(inputs=[_t("h", ["B", 256]), _t("emb", [1024, 256])], outputs=[_t("l", ["B", 1024])])
        self.assertEqual(_lm_head_attrs(tied), {"flops": f"{2 * 256 * 1024}*(B)"})

    def test_conv_flops(self) -> None:
        ctx = _Ctx(inputs=[_t("px", [1, 3, 112, 112])], weights=[_t("w", [128, 3, 14, 14]), _t("b", [128])],
                   outputs=[_t("y", [1, 128, 8, 8])])
        self.assertEqual(_conv_attrs(ctx), {"flops": 2 * 3 * 14 * 14 * 128 * 64})

    def test_product_expr(self) -> None:
        self.assertEqual(_product_expr([2, 3], 4), 24)
        self.assertEqual(_product_expr(["B*S", 4], 2), "8*(B*S)")
        self.assertEqual(_product_expr(["B"], 1), "(B)")


class BuiltinRuleTablesTest(unittest.TestCase):
    def test_roofsim_rule_set_maps_capture_stub(self) -> None:
        reg = CanonicalOpRegistry().load_builtin("roofsim")
        self.assertEqual(reg.resolve("roofsim_capture::attention").canonical_op, OpType.ATTENTION)
        self.assertIn("roofsim", {r.framework for r in default_registry().rules})

    def test_sglang_module_rules(self) -> None:
        reg = default_registry()
        expected = {
            "module::sglang.srt.layers.layernorm.RMSNorm": (OpType.NORM, OpType.ELEMENTWISE),
            "module::sglang.srt.layers.layernorm.Gemma3RMSNorm": (OpType.NORM, OpType.ELEMENTWISE),
            "module::sglang.srt.layers.activation.SiluAndMul": (OpType.ACTIVATION, None),
            "module::sglang.srt.layers.moe.topk.TopK": (OpType.MOE_ROUTER, None),
            "module::sglang.srt.layers.moe.fused_moe_triton.layer.FusedMoE": (OpType.MOE_FUSED, None),
            "module::sglang.srt.layers.logits_processor.LogitsProcessor": (OpType.LM_HEAD, None),
            "module::sglang.srt.layers.rotary_embedding.rope_variant.DeepseekScalingRotaryEmbedding":
                (OpType.ELEMENTWISE, None),
        }
        for name, (op, prologue) in expected.items():
            with self.subTest(name=name):
                rule = reg.resolve(name)
                self.assertIsNotNone(rule)
                self.assertTrue(rule.is_module_rule)
                self.assertEqual(rule.canonical_op, op)
                self.assertEqual(rule.prologue_op, prologue)

    def test_new_aten_mappings(self) -> None:
        reg = default_registry()
        self.assertEqual(reg.resolve("aten::conv2d").canonical_op, OpType.GEMM)
        self.assertEqual(reg.resolve("aten::avg_pool2d").canonical_op, OpType.ELEMENTWISE)
        self.assertEqual(reg.resolve("aten::bitwise_not").canonical_op, OpType.ELEMENTWISE)
        for skipped in ("aten::numpy_T", "aten::randint", "aten::empty_strided"):
            self.assertTrue(reg.resolve(skipped).skip, skipped)

    def test_no_model_family_names_in_builtin_rules(self) -> None:
        """Module rules name generic layer classes only: full pattern, class name included."""
        families = re.compile(
            r"llama|qwen|mixtral|mistral|deepseek|gemma|phi\d|siglip|dbrx|gpt|oai|glm|ernie|bailing|kimi|minimax",
            re.IGNORECASE,
        )
        for rule in default_registry().rules:
            if rule.is_module_rule:
                with self.subTest(pattern=rule.target_pattern):
                    self.assertIsNone(families.search(rule.target_pattern))

    def test_prologue_op_json_roundtrip_and_validation(self) -> None:
        reg = CanonicalOpRegistry()
        reg.load_rules([{"pattern": "module::x.Norm", "canonical_op": "norm", "prologue_op": "elementwise"}])
        rule = reg.resolve("module::x.Norm")
        self.assertEqual(rule.prologue_op, OpType.ELEMENTWISE)
        self.assertEqual(rule.to_dict()["prologue_op"], "elementwise")
        self.assertEqual(OpMappingRule.from_dict(rule.to_dict()).prologue_op, OpType.ELEMENTWISE)
        with self.assertRaises(ValueError):
            OpMappingRule("module::y", OpType.NORM, prologue_op="not_an_op")


class ManifestFormatTest(unittest.TestCase):
    def setUp(self) -> None:
        import manifest

        self.manifest = manifest

    def test_shipped_manifests_validate(self) -> None:
        for fw in ("sglang", "vllm"):
            with self.subTest(framework=fw):
                self.assertEqual(self.manifest.validate(self.manifest.load(fw)), [])

    def test_sglang_manifest_covers_required_structures(self) -> None:
        doc = self.manifest.load("sglang")
        self.assertEqual({f["structure"] for f in doc["families"]} & self.manifest.REQUIRED_STRUCTURES,
                         self.manifest.REQUIRED_STRUCTURES)

    def test_validation_catches_errors(self) -> None:
        doc = copy.deepcopy(self.manifest.load("sglang"))
        fam = doc["families"][0]
        fam["unmapped_allow_list"] = {"x::y": "short"}
        fam["expected"]["num_layers"] = 1
        fam["model_class"] = "Nope"
        doc["families"].append(copy.deepcopy(doc["families"][1]))
        errors = self.manifest.validate(doc)
        self.assertTrue(any("justification" in e for e in errors))
        self.assertTrue(any("num_layers" in e for e in errors))
        self.assertTrue(any("model_class" in e for e in errors))
        self.assertTrue(any("duplicate id" in e for e in errors))
        doc["families"] = [f for f in doc["families"] if f["structure"] != "vlm"]
        self.assertTrue(any("required structures" in e for e in self.manifest.validate(doc)))


def _mini_graph(layers: int, folded: bool) -> SimGraph:
    """embed -> [norm, attn(with KV cache), gemm] x layers -> lm_head."""
    g = SimGraph(graph_id="g", symbolic_dims={"B": "B", "S_new": "S_new", "S_ctx": "S_ctx"})
    g.nodes.append(SimNode("emb", OpType.EMBEDDING, inputs=[_t("ids", ["B*S_new"], "int64")],
                           weights=[_t("we", [64, 16])], outputs=[_t("h0", ["B*S_new", 16])]))
    prev = "emb"
    if folded:
        from roofsim.ir.simgraph import LayerGroup

        g.layer_groups.append(LayerGroup("blk", repeat=layers))
    for i in range(1 if folded else layers):
        gid = "blk" if folded else None
        ids = [f"n{i}", f"a{i}", f"g{i}"]
        g.nodes += [
            SimNode(ids[0], OpType.NORM, layer_group_id=gid, inputs=[_t("x", ["B*S_new", 16])],
                    weights=[_t(f"wn{i}", [16])], outputs=[_t(f"y{i}", ["B*S_new", 16])]),
            SimNode(ids[1], OpType.ATTENTION, layer_group_id=gid,
                    inputs=[_t("q", ["B*S_new", 16]), _t("kc", ["B", "S_ctx", 4])],
                    outputs=[_t(f"o{i}", ["B*S_new", 16])],
                    attributes={"attention_kind": "gqa", "num_q_heads": 4, "num_kv_heads": 1}),
            SimNode(ids[2], OpType.GEMM, layer_group_id=gid, inputs=[_t("o", ["B*S_new", 16])],
                    weights=[_t(f"wg{i}", [16, 16])], outputs=[_t(f"z{i}", ["B*S_new", 16])]),
        ]
        for a, b in zip([prev, *ids[:-1]], ids, strict=True):
            g.edges.append(SimEdge(a, b))
        prev = ids[-1]
    g.nodes.append(SimNode("head", OpType.LM_HEAD, inputs=[_t("h", ["B", 16])], weights=[_t("wl", [64, 16])],
                           outputs=[_t("logits", ["B", 64])]))
    g.edges.append(SimEdge(prev, "head"))
    return g


class StructuralChecksTest(unittest.TestCase):
    def setUp(self) -> None:
        import checks

        self.checks = checks
        self.folded, self.flat = _mini_graph(3, True), _mini_graph(3, False)

    def test_folding_and_weights_pass(self) -> None:
        params = self.checks.weight_bytes(self.flat)
        self.assertEqual(self.checks.check_folding(self.folded, self.flat, 3), [])
        self.assertEqual(self.checks.check_weights(self.folded, self.flat, {}, params), [])
        self.assertEqual(self.checks.check_validate_roundtrip(self.folded), [])

    def test_folding_detects_wrong_repeat(self) -> None:
        self.assertTrue(self.checks.check_folding(self.folded, self.flat, 4))
        self.assertTrue(self.checks.check_folding(self.flat, self.flat, 3))

    def test_weights_detect_missing_and_explain_unread(self) -> None:
        params = self.checks.weight_bytes(self.flat)
        self.assertTrue(self.checks.check_weights(self.folded, self.flat, {}, params + 2))
        report = {"unread_weights": {"p": 10.0}, "derived_weights": {"d": 8.0}}
        self.assertEqual(self.checks.check_weights(self.folded, self.flat, report, params + 2), [])

    def test_primitives(self) -> None:
        exp = {"op_types": ["embedding", "norm", "attention", "gemm", "lm_head"], "attention_kind": "gqa",
               "num_q_heads": 4, "num_kv_heads": 1, "moe": False}
        self.assertEqual(self.checks.check_primitives(self.folded, exp, "decode"), [])
        bad = dict(exp, attention_kind="mla", op_types=[*exp["op_types"], "moe_router"])
        errors = self.checks.check_primitives(self.folded, bad, "decode")
        self.assertTrue(any("attention_kind" in e for e in errors))
        self.assertTrue(any("missing op types" in e for e in errors))
        moe = dict(exp, moe=True, top_k=2, n_experts=8)
        self.assertTrue(any("MoE" in e for e in self.checks.check_primitives(self.folded, moe, "decode")))

    def test_unmapped_allow_list(self) -> None:
        report = {"unmapped_ops": {"x::a": 1, "x::b": 2}}
        self.assertEqual(len(self.checks.check_unmapped(report, {})), 2)
        self.assertEqual(self.checks.check_unmapped(report, {"x::a": "why", "x::b": "why"}), [])

    def test_scaling_signature(self) -> None:
        small = _mini_graph(3, True)
        big = _mini_graph(32, True)
        for n in big.nodes:
            for t in [*n.inputs, *n.weights, *n.outputs]:
                t.shape = [d * 8 if isinstance(d, int) else d for d in t.shape]
        self.assertEqual(self.checks.check_scaling(small, big, 3, 32), [])
        self.assertTrue(self.checks.check_scaling(small, big, 3, 30))
        big.nodes[1].op_type = OpType.ELEMENTWISE
        self.assertTrue(self.checks.check_scaling(small, big, 3, 32))


if __name__ == "__main__":
    unittest.main()
