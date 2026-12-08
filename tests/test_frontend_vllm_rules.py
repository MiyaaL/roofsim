"""Torch-free unit tests for the vLLM rules and MoE capture stubs added for the vLLM model suite (Issue #58)."""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "src"), str(ROOT / "tests"), str(ROOT / "tests" / "model_suite")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import cross_framework  # noqa: E402
import manifest  # noqa: E402

from roofsim.frontends import capture_ops  # noqa: E402
from roofsim.frontends.attribute_extractors import (  # noqa: E402
    _bshd_attention_attrs,
    _experts_attrs,
    _router_attrs,
)
from roofsim.frontends.op_registry import CanonicalOpRegistry, default_registry  # noqa: E402
from roofsim.ir.simgraph import LayerGroup, OpType, SimEdge, SimGraph, SimNode, TensorMeta  # noqa: E402

# Model-family names and attention-backend names that no vLLM rule pattern may
# carry (rules match generic layer classes / op-name shapes instead).
FORBIDDEN_IDENTIFIER = re.compile(
    r"llama|qwen|mixtral|mistral|deepseek|gemma|phi\d|siglip|dbrx|gpt_?oss|oai|glm|ernie|bailing|kimi|minimax|"
    r"falcon|olmo|sdpa|flashinfer|triton|aiter",
    re.IGNORECASE,
)


class _Ctx:
    def __init__(self, inputs=(), weights=(), outputs=(), args=(), arg_tensors=()):
        self.inputs, self.weights, self.outputs = list(inputs), list(weights), list(outputs)
        self.args, self.arg_tensors = list(args), list(arg_tensors)
        self.kwargs, self.base_name = {}, ""


def _t(name: str, shape: list, dtype: str = "bf16") -> TensorMeta:
    return TensorMeta(name=name, shape=shape, dtype=dtype)


class VllmModuleRulesTest(unittest.TestCase):
    def test_generic_layer_classes_collapse(self) -> None:
        reg = default_registry()
        L = "module::vllm.model_executor.layers"
        expected = {
            f"{L}.layernorm.RMSNorm": (OpType.NORM, OpType.ELEMENTWISE),
            f"{L}.layernorm.VariantRMSNorm": (OpType.NORM, OpType.ELEMENTWISE),
            f"{L}.layernorm.LayerNorm": (OpType.NORM, OpType.ELEMENTWISE),
            f"{L}.activation.SiluAndMul": (OpType.ACTIVATION, None),
            f"{L}.activation.GeluAndMul": (OpType.ACTIVATION, None),
            f"{L}.rotary_embedding.base.RotaryEmbedding": (OpType.ELEMENTWISE, None),
            f"{L}.rotary_embedding.some_scaling_rope.SomeScalingRotaryEmbedding": (OpType.ELEMENTWISE, None),
            f"{L}.logits_processor.LogitsProcessor": (OpType.LM_HEAD, None),
        }
        for name, (op, prologue) in expected.items():
            with self.subTest(name=name):
                rule = reg.resolve(name)
                self.assertIsNotNone(rule)
                self.assertEqual(rule.framework, "vllm")
                self.assertTrue(rule.is_module_rule)
                self.assertEqual(rule.canonical_op, op)
                self.assertEqual(rule.prologue_op, prologue)

    def test_norm_and_activation_kinds(self) -> None:
        reg = default_registry()
        rule = reg.resolve("module::vllm.model_executor.layers.layernorm.LayerNorm")
        self.assertEqual(rule.default_attributes, {"norm_kind": "layernorm"})
        rule = reg.resolve("module::vllm.model_executor.layers.activation.GeluAndMul")
        self.assertEqual(rule.default_attributes, {"activation_kind": "gelu_and_mul"})

    def test_vit_attention_wrappers_are_attention_not_glob_custom(self) -> None:
        reg = CanonicalOpRegistry().load_builtin("vllm")
        for op in ("backend_a_wrapper", "backend_b_maxseqlen_wrapper"):
            with self.subTest(op=op):
                rule = reg.resolve(f"vllm::{op}")
                self.assertEqual(rule.canonical_op, OpType.ATTENTION)
                self.assertIs(rule.attribute_extractor, _bshd_attention_attrs)

    def test_variant_classes_match_by_suffix_only(self) -> None:
        reg = default_registry()
        L = "module::vllm.model_executor.layers"
        self.assertEqual(reg.resolve(f"{L}.layernorm.AnyRMSNorm").default_attributes, {"norm_kind": "rmsnorm"})
        self.assertEqual(reg.resolve(f"{L}.rotary_embedding.x_rope.XRotaryEmbedding").default_attributes,
                         {"elementwise_kind": "rope"})
        for name in (f"{L}.layernorm.RMSNormGated", f"{L}.rotary_embedding.base.RotaryEmbeddingBase",
                     "module::other.layers.layernorm.AnyRMSNorm"):
            with self.subTest(name=name):
                self.assertIsNone(reg.resolve(name))

    def test_rules_name_no_model_family(self) -> None:
        for rule in default_registry(["vllm"]).rules:
            with self.subTest(pattern=rule.target_pattern):
                self.assertIsNone(FORBIDDEN_IDENTIFIER.search(rule.target_pattern))


class BshdAttentionAttrsTest(unittest.TestCase):
    def test_vit_mha(self) -> None:
        q = _t("q", [1, 64, 4, 32])
        attrs = _bshd_attention_attrs(_Ctx(arg_tensors=[q, _t("k", [1, 64, 4, 32]), _t("v", [1, 64, 4, 32])]))
        self.assertEqual(attrs, {"num_q_heads": 4, "num_kv_heads": 4, "head_dim": 32, "attention_kind": "mha",
                                 "kv_len": 64, "kv_cache_inputs": [], "is_causal": False})

    def test_gqa_symbolic_seq(self) -> None:
        q, k = _t("q", ["B", "S", 8, 16]), _t("k", ["B", "S", 2, 16])
        attrs = _bshd_attention_attrs(_Ctx(arg_tensors=[q, k, k]))
        self.assertEqual((attrs["attention_kind"], attrs["kv_len"]), ("gqa", "S"))

    def test_malformed_inputs_do_not_raise(self) -> None:
        attrs = _bshd_attention_attrs(_Ctx(arg_tensors=[_t("q", [4, 8])]))
        self.assertEqual(attrs, {"kv_cache_inputs": [], "is_causal": False})


class MoeStubRulesTest(unittest.TestCase):
    def test_stub_ops_map_to_router_and_experts(self) -> None:
        reg = CanonicalOpRegistry().load_builtin("roofsim")
        router = reg.resolve(capture_ops.MOE_ROUTER_OP)
        experts = reg.resolve(capture_ops.MOE_EXPERTS_OP)
        self.assertEqual((router.canonical_op, router.attribute_extractor), (OpType.MOE_ROUTER, _router_attrs))
        self.assertEqual((experts.canonical_op, experts.attribute_extractor), (OpType.MOE_FUSED, _experts_attrs))

    def test_router_attrs_from_stub_signature(self) -> None:
        ctx = _Ctx(inputs=[_t("logits", ["T", 8])], weights=[_t("bias", [8], "fp32")],
                   outputs=[_t("w", ["T", 2], "fp32"), _t("ids", ["T", 2], "int32")])
        self.assertEqual(_router_attrs(ctx), {"top_k": 2, "n_routed_experts": 8})

    def test_experts_attrs_from_stub_signature(self) -> None:
        ctx = _Ctx(inputs=[_t("x", ["T", 256]), _t("w", ["T", 2], "fp32"), _t("ids", ["T", 2], "int32")],
                   weights=[_t("w13", [8, 512, 256]), _t("w2", [8, 256, 256])], outputs=[_t("y", ["T", 256])])
        attrs = _experts_attrs(ctx)
        self.assertEqual((attrs["n_experts"], attrs["top_k"]), (8, 2))
        self.assertEqual(attrs["flops"], f"{2 * 2 * (512 * 256 + 256 * 256)}*(T)")

    def test_stub_constants_are_torch_free(self) -> None:
        self.assertEqual(capture_ops.MOE_ROUTER_OP, "roofsim_capture::moe_router")
        self.assertEqual(capture_ops.MOE_EXPERTS_OP, "roofsim_capture::moe_experts")
        self.assertNotIn("torch", sys.modules.get("roofsim.frontends.capture_ops").__dict__)


class VllmManifestTest(unittest.TestCase):
    def test_manifest_is_verified_and_covers_all_structures(self) -> None:
        doc = manifest.load("vllm")
        self.assertTrue(doc["verified"])
        self.assertEqual(manifest.validate(doc), [])
        self.assertEqual(doc["tested_with"]["vllm"], "0.34.0")
        self.assertEqual({f["structure"] for f in doc["families"]}, set(manifest.STRUCTURES))

    def test_shared_families_use_identical_reduced_configs(self) -> None:
        """Cross-framework comparison needs the same reduced config on both sides."""
        vllm, sglang = manifest.load("vllm"), manifest.load("sglang")
        shared = set(manifest.family_ids(vllm)) & set(manifest.family_ids(sglang))
        self.assertTrue(shared)
        for fid in sorted(shared):
            with self.subTest(family=fid):
                self.assertEqual(manifest.family(vllm, fid)["config"], manifest.family(sglang, fid)["config"])
                self.assertEqual(manifest.family(vllm, fid)["expected"], manifest.family(sglang, fid)["expected"])


def _capture(qkv_split: bool = False, param_bytes: int = 1000) -> dict:
    """A 2-layer capture document: [norm, qkv gemm(s), attention, o gemm] x 2 + lm_head."""
    nodes = [SimNode("emb", OpType.EMBEDDING, inputs=[_t("ids", ["B"], "int64")], weights=[_t("we", [64, 8])],
                     outputs=[_t("h", ["B", 8])])]
    block = [SimNode("n", OpType.NORM, inputs=[_t("x", ["B", 8])], weights=[_t("wn", [8])], outputs=[_t("y", ["B", 8])])]
    if qkv_split:
        block += [SimNode(f"{p}", OpType.GEMM, inputs=[_t("x", ["B", 8])], weights=[_t(f"w{p}", [8, 8])],
                          outputs=[_t(p, ["B", 8])]) for p in ("q", "k", "v")]
    else:
        block += [SimNode("qkv", OpType.GEMM, inputs=[_t("x", ["B", 8])], weights=[_t("wqkv", [24, 8])],
                          outputs=[_t("qkv", ["B", 24])])]
    block += [SimNode("a", OpType.ATTENTION, inputs=[_t("q", ["B", 8])], outputs=[_t("o", ["B", 8])]),
              SimNode("o", OpType.GEMM, inputs=[_t("o", ["B", 8])], weights=[_t("wo", [8, 8])],
                      outputs=[_t("y", ["B", 8])])]
    for n in block:
        n.layer_group_id = "g"
    nodes += block + [SimNode("head", OpType.LM_HEAD, inputs=[_t("x", ["B", 8])], weights=[_t("wh", [64, 8])],
                               outputs=[_t("l", ["B", 64])])]
    ids = [n.node_id for n in nodes]
    edges = [SimEdge(a, b) for a, b in zip(ids, ids[1:], strict=False)]
    graph = SimGraph(graph_id="c", nodes=nodes, edges=edges, layer_groups=[LayerGroup(group_id="g", repeat=2)])
    entry = {"graph": graph.to_dict()}
    return {"model_class": "M", "param_bytes": param_bytes, "phases": {"prefill": entry, "decode": entry}}


class CrossFrameworkTest(unittest.TestCase):
    def test_summary_counts_expand_layer_groups(self) -> None:
        summary = cross_framework.summarize(_capture())["phases"]["prefill"]
        self.assertEqual(summary["ops"]["attention"], 2)
        self.assertEqual(summary["ops"]["gemm_w"], 4)
        self.assertEqual(summary["block_ops"]["gemm_w"], 2)
        self.assertEqual(summary["ops"]["lm_head"], 1)
        self.assertEqual(summary["repeats"], [2])
        # (64*8 emb + 64*8 head) + 2 x (8 norm + 24*8 qkv + 8*8 o), bf16
        self.assertEqual(summary["weight_bytes"], 2.0 * (64 * 8 * 2 + 2 * (8 + 24 * 8 + 8 * 8)))

    def test_identical_captures_are_consistent(self) -> None:
        a = cross_framework.summarize(_capture())
        self.assertEqual(cross_framework.compare(a, a), [])
        self.assertEqual(cross_framework.param_notes(a, a), [])

    def test_fused_vs_separate_qkv_is_reported(self) -> None:
        a = cross_framework.summarize(_capture())
        b = cross_framework.summarize(_capture(qkv_split=True))
        diffs = cross_framework.compare(a, b, ("sglang", "vllm"))
        self.assertIn("prefill: ops.gemm_w sglang=4 vllm=8", diffs)
        self.assertIn("decode: block_ops.gemm_w sglang=2 vllm=4", diffs)
        # Same bytes (3 x [8, 8] == [24, 8]): only the GEMM split differs.
        self.assertFalse(any("weight bytes" in d for d in diffs))

    def test_param_bytes_are_a_note_not_a_structural_difference(self) -> None:
        a = cross_framework.summarize(_capture(param_bytes=1000))
        b = cross_framework.summarize(_capture(param_bytes=1256))
        self.assertEqual(cross_framework.compare(a, b), [])
        self.assertEqual(cross_framework.param_notes(a, b), ["param bytes a=1000 b=1256 (delta +256)"])

    def test_failed_capture_and_missing_phase(self) -> None:
        good = cross_framework.summarize(_capture())
        bad = cross_framework.summarize({"error": "boom"})
        self.assertEqual(cross_framework.compare(good, bad, ("x", "y")), ["y capture failed: boom"])
        partial = cross_framework.summarize(_capture())
        del partial["phases"]["decode"]
        self.assertEqual(cross_framework.compare(good, partial, ("x", "y")), ["decode: captured only by x"])

    def test_committed_sglang_reference_covers_vllm_families(self) -> None:
        reference = cross_framework.load_summaries(cross_framework.SGLANG_REFERENCE)
        self.assertEqual(set(manifest.family_ids(manifest.load("vllm"))), set(reference))
        for fid, summary in reference.items():
            with self.subTest(family=fid):
                self.assertNotIn("error", summary)
                self.assertEqual(set(summary["phases"]), {"prefill", "decode"})

    def test_load_summaries_rejects_foreign_documents(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.json"
            path.write_text('{"schema": "other"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                cross_framework.load_summaries(path)
            (Path(tmp) / "fam.capture.json").write_text(json.dumps(_capture()), encoding="utf-8")
            self.assertEqual(set(cross_framework.load_summaries(Path(tmp))), {"fam"})


if __name__ == "__main__":
    unittest.main()
