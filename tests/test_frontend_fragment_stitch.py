"""Torch-free unit tests for online fragment stitching (M4-01c, Issue #61).

Synthetic fragment sequences mimic what a production runtime's
``torch.compile`` backend receives when Dynamo breaks the forward at every
attention call: per layer a QKV fragment, a KV-store fragment whose outputs
only the untraced attention kernel reads, a resume fragment that receives the
attention output from Dynamo's value stack, and the MLP fragments.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from roofsim.frontends.fragment_stitch import (  # noqa: E402
    BOUNDARY_ATTENTION_OP,
    FragmentCall,
    FragmentSpec,
    OutputSpec,
    PlaceholderSpec,
    TensorRef,
    build_model_graph,
    compare_summaries,
    graph_summary,
    is_stack_source,
    rebind_lm_head_rows,
    split_forwards,
    stitch_forward,
    symbolize_variants,
)
from roofsim.ir.simgraph import OpType, SimGraph, SimNode, TensorMeta  # noqa: E402

H, QH, KVH, D, FFN, V = 64, 4, 2, 16, 128, 256
POOL = 32  # KV pool slots
SRC = "test_runtime_hook"  # source_frontend: the stitcher has no framework default


def _t(name: str, shape: list, dtype: str = "bf16") -> TensorMeta:
    return TensorMeta(name=name, shape=list(shape), dtype=dtype)


def _node(nid: str, op: OpType, inputs: list[TensorMeta], outputs: list[TensorMeta],
          weights: list[TensorMeta] | None = None, **attrs) -> SimNode:
    return SimNode(node_id=nid, op_type=op, name=nid, inputs=inputs, weights=weights or [], outputs=outputs,
                   attributes=dict(attrs))


def _spec(fid: str, frame: int, placeholders: list[PlaceholderSpec], nodes: list[SimNode],
          outputs: list[OutputSpec], node_inputs: dict, edges: list[tuple[str, str, str]] = ()) -> FragmentSpec:
    from roofsim.ir.simgraph import SimEdge

    graph = SimGraph(graph_id=fid, source_frontend="sglang_runtime_hook", nodes=nodes,
                     edges=[SimEdge(src=a, dst=b, tensor_name=t) for a, b, t in edges])
    return FragmentSpec(fragment_id=fid, graph=graph, placeholders=placeholders, outputs=outputs,
                        node_inputs=node_inputs, frame_id=frame, num_fx_nodes=len(nodes) + len(placeholders))


def _act(name: str, *, stack: bool = False, local: bool = True) -> PlaceholderSpec:
    return PlaceholderSpec(name=name, kind="activation", stack=stack, local=local)


def _w(name: str, key: str) -> PlaceholderSpec:
    return PlaceholderSpec(name=name, kind="weight", weight_key=key, local=False)


def make_specs(tokens: int, tag: str = "") -> dict[str, FragmentSpec]:
    """One set of fragments compiled for ``tokens`` (static shapes, as in a live run)."""
    T = tokens
    s = {}

    def add(spec: FragmentSpec) -> None:
        s[spec.fragment_id] = spec

    add(_spec(f"embed{tag}", 1, [_act("ids"), _w("w", "embed.weight")],
              [_node("emb", OpType.EMBEDDING, [_t("ids", [T], "int64")], [_t("emb", [T, H])],
                     [_t("embed.weight", [V, H])])],
              [OutputSpec(nodes=("emb",))], {"emb": [(0, "ids")]}))
    add(_spec(f"norm0{tag}", 2, [_act("x"), _w("w", "norm.weight")],
              [_node("n", OpType.NORM, [_t("x", [T, H])], [_t("n", [T, H])], [_t("norm.weight", [H])])],
              [OutputSpec(nodes=("n",))], {"n": [(0, "x")]}))
    # QKV projection + rope; positions are runtime state read by the rope node.
    add(_spec(f"qkv{tag}", 3, [_act("x"), _w("w", "qkv_proj.weight"), _act("pos")],
              [_node("g", OpType.GEMM, [_t("x", [T, H])], [_t("g", [T, (QH + 2 * KVH) * D])],
                     [_t("qkv_proj.weight", [(QH + 2 * KVH) * D, H])]),
               _node("r", OpType.ELEMENTWISE, [_t("q", [T, QH * D]), _t("k", [T, KVH * D]), _t("pos", [T], "int64")],
                     [_t("rq", [T, QH * D]), _t("rk", [T, KVH * D])], elementwise_kind="rope")],
              [OutputSpec(nodes=("r",)), OutputSpec(nodes=("r",)), OutputSpec(nodes=("g",))],
              {"g": [(0, "x")], "r": [(2, "pos")]}, edges=[("g", "r", "q"), ("g", "r", "k")]))
    # k / v reshaped to [T, kv_heads, head_dim] (views, no nodes).
    add(_spec(f"kvview{tag}", 4, [_act("k"), _act("v")], [],
              [OutputSpec(passthrough=(0,)), OutputSpec(passthrough=(1,))], {}))
    # KV store (skipped op) + q / cache views returned for the untraced kernel.
    add(_spec(f"kvstore{tag}", 5, [_act("k"), _act("v"), _act("kbuf", local=False), _act("vbuf", local=False),
                                   _act("q")], [],
              [OutputSpec(passthrough=(4,)), OutputSpec(passthrough=(2,)), OutputSpec(passthrough=(3,))], {}))
    # Resume after the attention call: output restored from the value stack.
    add(_spec(f"resume{tag}", 6, [_act("stack0", stack=True)], [], [OutputSpec(passthrough=(0,))], {}))
    add(_spec(f"oproj{tag}", 7, [_act("x"), _w("w", "o_proj.weight")],
              [_node("g", OpType.GEMM, [_t("x", [T, H])], [_t("g", [T, H])], [_t("o_proj.weight", [H, H])])],
              [OutputSpec(nodes=("g",))], {"g": [(0, "x")]}))
    add(_spec(f"addnorm{tag}", 8, [_act("x"), _act("res"), _w("w", "norm.weight")],
              [_node("add", OpType.ELEMENTWISE, [_t("x", [T, H]), _t("res", [T, H])], [_t("add", [T, H])]),
               _node("n", OpType.NORM, [_t("add", [T, H])], [_t("n", [T, H])], [_t("norm.weight", [H])])],
              [OutputSpec(nodes=("add",)), OutputSpec(nodes=("n",))],
              {"add": [(0, "x"), (1, "res")]}, edges=[("add", "n", "add")]))
    add(_spec(f"up{tag}", 9, [_act("x"), _w("w", "gate_up.weight")],
              [_node("g", OpType.GEMM, [_t("x", [T, H])], [_t("g", [T, FFN])], [_t("gate_up.weight", [2 * FFN, H])])],
              [OutputSpec(nodes=("g",))], {"g": [(0, "x")]}))
    add(_spec(f"down{tag}", 10, [_act("x"), _w("w", "down.weight")],
              [_node("g", OpType.GEMM, [_t("x", [T, FFN])], [_t("g", [T, H])], [_t("down.weight", [H, FFN])])],
              [OutputSpec(nodes=("g",))], {"g": [(0, "x")]}))
    # Logits written into a runtime buffer (nothing returned); tied embedding weight.
    add(_spec(f"head{tag}", 11, [_act("buf", local=False), _act("x"), _w("w", "lm_head.weight")],
              [_node("lm", OpType.LM_HEAD, [_t("x", [T, H])], [_t("buf", [T, V])], [_t("lm_head.weight", [V, H])],
                     flops=2 * T * V * H)],
              [], {"lm": [(1, "x"), (0, "buf")]}))
    return s


class Run:
    """Allocates tensor identities and records the calls of synthetic forwards."""

    def __init__(self, layers: int = 3) -> None:
        self.layers = layers
        self.addr = 1000
        self.weights: dict[str, TensorRef] = {}
        self.calls: list[FragmentCall] = []
        self.kbuf = [self.ref([POOL, KVH, D]) for _ in range(layers)]
        self.vbuf = [self.ref([POOL, KVH, D]) for _ in range(layers)]

    def ref(self, shape: list[int], dtype: str = "bf16", *, alias: str | None = None) -> TensorRef:
        self.addr += 1
        return TensorRef(key=f"t{self.addr}", shape=tuple(shape), dtype=dtype, bytes_per_elem=2.0, alias=alias)

    def weight(self, name: str, shape: list[int]) -> TensorRef:
        if name not in self.weights:
            self.weights[name] = self.ref(shape)
        return self.weights[name]

    def call(self, fid: str, inputs: list, outputs: list) -> list:
        self.calls.append(FragmentCall(fid, tuple(inputs), tuple(outputs)))
        return outputs

    def forward(self, T: int, tag: str = "", *, attention_out: TensorRef | None = None,
                opaque_layer: int | None = None) -> list[FragmentCall]:
        start = len(self.calls)
        ids = self.ref([T], "int64")
        pos = self.ref([T], "int64")
        emb_w = self.weight("embed", [V, H])
        (h,) = self.call(f"embed{tag}", [ids, emb_w], [self.ref([T, H])])
        residual = h
        (x,) = self.call(f"norm0{tag}", [h, self.weight("norm_in0", [H])], [self.ref([T, H])])
        for layer in range(self.layers):
            q, k, v = self.call(f"qkv{tag}", [x, self.weight(f"qkv{layer}", [(QH + 2 * KVH) * D, H]), pos],
                                [self.ref([T, QH * D]), self.ref([T, KVH * D]), self.ref([T, KVH * D])])
            k3, v3 = self.call(f"kvview{tag}", [k, v], [
                TensorRef(k.key + "v", (T, KVH, D), "bf16", 2.0), TensorRef(v.key + "v", (T, KVH, D), "bf16", 2.0)])
            self.call(f"kvstore{tag}", [k3, v3, self.kbuf[layer], self.vbuf[layer], q], [
                TensorRef(q.key + "q", (T, QH, D), "bf16", 2.0),
                TensorRef(self.kbuf[layer].key + "c", (POOL // 4, KVH, 4, D), "bf16", 2.0),
                TensorRef(self.vbuf[layer].key + "c", (POOL // 4, KVH, 4, D), "bf16", 2.0)])
            if opaque_layer == layer:
                stack = self.ref([T, 3])  # not an attention-shaped result
            else:
                stack = attention_out if attention_out is not None and layer == 1 else self.ref([T, QH, D])
            (o,) = self.call(f"resume{tag}", [stack], [TensorRef(stack.key + "f", (T, QH * D), "bf16", 2.0)])
            (a,) = self.call(f"oproj{tag}", [o, self.weight(f"o{layer}", [H, H])], [self.ref([T, H])])
            residual, x = self.call(f"addnorm{tag}", [a, residual, self.weight(f"n_post{layer}", [H])],
                                    [self.ref([T, H]), self.ref([T, H])])
            (u,) = self.call(f"up{tag}", [x, self.weight(f"up{layer}", [2 * FFN, H])], [self.ref([T, FFN])])
            (d,) = self.call(f"down{tag}", [u, self.weight(f"down{layer}", [H, FFN])], [self.ref([T, H])])
            residual, x = self.call(f"addnorm{tag}", [d, residual, self.weight(f"n_next{layer}", [H])],
                                    [self.ref([T, H]), self.ref([T, H])])
        self.call(f"head{tag}", [self.ref([T, V]), x, emb_w], [])
        return self.calls[start:]


def _all_specs(sizes=(1, 2, 4)) -> dict[str, FragmentSpec]:
    specs: dict[str, FragmentSpec] = {}
    for T in sizes:
        specs.update(make_specs(T, f"_{T}"))
    return specs


class StitchForwardTest(unittest.TestCase):
    def setUp(self) -> None:
        self.specs = make_specs(4)
        self.run = Run(layers=3)
        self.calls = self.run.forward(4)
        self.st = stitch_forward(self.specs, self.calls, source_frontend=SRC)

    def test_attention_recovered_at_every_graph_break(self) -> None:
        g = self.st.graph
        self.assertEqual(g.validate(), [])
        attn = [n for n in g.nodes if n.op_type is OpType.ATTENTION]
        self.assertEqual(len(attn), 3)
        self.assertEqual(Counter(b.kind for b in self.st.boundaries), {"attention": 3})
        for n in attn:
            a = n.attributes
            self.assertEqual(a["source_op"], BOUNDARY_ATTENTION_OP)
            self.assertEqual((a["num_q_heads"], a["num_kv_heads"], a["head_dim"], a["v_head_dim"]), (QH, KVH, D, D))
            self.assertEqual(a["attention_kind"], "gqa")
            shapes = [t.shape for t in n.inputs]
            self.assertEqual(shapes[0], [4, QH * D])  # token-flattened query
            self.assertIn([4, KVH * D], shapes)  # in-step k / v
            self.assertIn(["B", "S_ctx", KVH * D], shapes)  # canonical KV cache
            self.assertEqual(n.outputs[0].shape, [4, QH * D])

    def test_data_flow_through_the_boundary(self) -> None:
        g = self.st.graph
        nodes = {n.node_id: n for n in g.nodes}
        attn = next(n for n in g.topological_order() if n.op_type is OpType.ATTENTION)
        preds = {e.src for e in g.edges if e.dst == attn.node_id}
        succs = {e.dst for e in g.edges if e.src == attn.node_id}
        self.assertTrue(any(nodes[p].op_type is OpType.ELEMENTWISE for p in preds))  # rope'd q / k
        self.assertTrue(any(nodes[p].op_type is OpType.GEMM for p in preds))  # v straight from qkv
        self.assertEqual([nodes[s].op_type for s in succs], [OpType.GEMM])  # o_proj
        # Exactly one connected chain: every node but the embedding has a predecessor.
        roots = [n.node_id for n in g.nodes if not any(e.dst == n.node_id for e in g.edges)]
        self.assertEqual([nodes[r].op_type for r in roots], [OpType.EMBEDDING])
        # Every edge carries the consumer's input tensor name.
        for e in g.edges:
            self.assertIn(e.tensor_name, {t.name for t in nodes[e.dst].inputs}, e)

    def test_runtime_state_is_external_not_a_boundary(self) -> None:
        ext = self.st.external_inputs
        self.assertTrue(any(":pos" in e for e in ext))  # positions read by rope
        self.assertTrue(any(":kbuf" in e for e in ext))  # KV pool
        self.assertTrue(any(":buf" in e for e in ext))  # logits buffer

    def test_tied_embedding_is_an_input_of_lm_head(self) -> None:
        lm = next(n for n in self.st.graph.nodes if n.op_type is OpType.LM_HEAD)
        self.assertEqual(lm.weights, [])
        self.assertIn("lm_head.weight", lm.attributes["tied_weights"])
        self.assertIn("lm_head.weight", {t.name for t in lm.inputs})

    def test_per_layer_weights_get_unique_names(self) -> None:
        names = [w.name for n in self.st.graph.nodes for w in n.weights]
        self.assertEqual(len(names), len(set(names)))
        self.assertIn("qkv_proj.weight", names)
        self.assertIn("qkv_proj.weight@2", names)
        self.assertEqual(sum(1 for x in names if x.startswith("norm.weight")), 1 + 2 * 3)

    def test_stats(self) -> None:
        stats = self.st.stats()
        self.assertEqual(stats["num_calls"], len(self.calls))
        self.assertEqual(stats["boundaries"], {"attention": 3})
        self.assertEqual(stats["unrecovered_boundaries"], [])
        self.assertGreater(stats["calls_with_zero_nodes"], 0)
        self.assertEqual(stats["stitched_nodes"], len(self.st.graph.nodes))

    def test_unknown_fragment_raises(self) -> None:
        with self.assertRaises(KeyError):
            stitch_forward(self.specs, [FragmentCall("nope", (), ())], source_frontend=SRC)


class BoundaryEdgeCasesTest(unittest.TestCase):
    def test_stale_stack_address_still_makes_a_boundary(self) -> None:
        """The attention output reuses the address of a tensor an earlier fragment returned."""
        specs = make_specs(4)
        run = Run(layers=3)
        calls = run.forward(4)
        # Layer 1's resume fragment receives the (freed, re-used) address of the
        # embedding output: an earlier, not the immediately preceding, call returned it.
        idx = [i for i, c in enumerate(calls) if c.fragment_id == "resume"][1]
        stale = calls[0].outputs[0]
        reused = TensorRef(stale.key, (4, QH, D), stale.dtype, stale.bytes_per_elem)
        calls[idx] = FragmentCall("resume", (reused,), calls[idx].outputs)
        st = stitch_forward(specs, calls, source_frontend=SRC)
        self.assertEqual(Counter(b.kind for b in st.boundaries), {"attention": 3})

    def test_unrecognised_untraced_code_is_reported(self) -> None:
        specs = make_specs(4)
        specs["resume"] = FragmentSpec(
            fragment_id="resume", graph=SimGraph(graph_id="resume"), placeholders=[_act("stack0", stack=True)],
            outputs=[OutputSpec(passthrough=(0,))], node_inputs={}, frame_id=6)
        run = Run(layers=2)
        calls = run.forward(4, opaque_layer=1)
        st = stitch_forward(specs, calls, source_frontend=SRC)
        kinds = Counter(b.kind for b in st.boundaries)
        self.assertEqual(kinds, {"attention": 1, "opaque": 1})
        opaque = next(n for n in st.graph.nodes if n.attributes.get("unrecovered"))
        self.assertIs(opaque.op_type, OpType.CUSTOM)
        self.assertEqual(len(st.stats()["unrecovered_boundaries"]), 1)

    def test_view_alias_links_producer(self) -> None:
        specs = {
            "a": _spec("a", 1, [_act("x")], [_node("n", OpType.ELEMENTWISE, [_t("x", [4, 8])], [_t("n", [4, 8])])],
                       [OutputSpec(nodes=("n",))], {"n": [(0, "x")]}),
            "b": _spec("b", 2, [_act("y")], [_node("m", OpType.ELEMENTWISE, [_t("y", [2, 16])], [_t("m", [2, 16])])],
                       [OutputSpec(nodes=("m",))], {"m": [(0, "y")]}),
        }
        x = TensorRef("x", (4, 8), "bf16", alias="mem0")
        out = TensorRef("o", (4, 8), "bf16", alias="mem1")
        view = TensorRef("o_view", (2, 16), "bf16", alias="mem1")
        st = stitch_forward(specs, [FragmentCall("a", (x,), (out,)), FragmentCall("b", (view,), (None,))], source_frontend=SRC)
        self.assertEqual([(e.src, e.dst) for e in st.graph.edges], [("c0.n", "c1.m")])

    def test_mla_like_boundary(self) -> None:
        """One shared latent KV head and V narrower than K: classified as MLA."""
        q = TensorRef("q", (4, 8, 96), "bf16")
        cache = TensorRef("c", (10, 1, 96), "bf16")
        out = TensorRef("o", (4, 8, 64), "bf16")
        specs = {
            "pre": _spec("pre", 1, [_act("x")], [_node("n", OpType.GEMM, [_t("x", [4, 8])], [_t("q", [4, 8, 96])])],
                         [OutputSpec(nodes=("n",)), OutputSpec(passthrough=(1,))], {"n": [(0, "x")]}),
            "post": _spec("post", 2, [_act("s", stack=True)], [_node("m", OpType.GEMM, [_t("s", [4, 512])],
                                                                         [_t("m", [4, 8])])],
                          [OutputSpec(nodes=("m",))], {"m": [(0, "s")]}),
        }
        specs["pre"].placeholders.append(_act("cache", local=False))
        x = TensorRef("x", (4, 8), "bf16")
        calls = [FragmentCall("pre", (x, cache), (q, cache)), FragmentCall("post", (out,), (None,))]
        st = stitch_forward(specs, calls, source_frontend=SRC)
        attn = next(n for n in st.graph.nodes if n.op_type is OpType.ATTENTION)
        self.assertEqual(attn.attributes["attention_kind"], "mla")
        self.assertEqual(attn.attributes["kv_lora_rank"], 64)
        self.assertEqual(attn.attributes["qk_rope_head_dim"], 32)


class ModelGraphTest(unittest.TestCase):
    def build(self, sizes=(1, 2, 4), layers=3):
        specs = _all_specs(sizes)
        run = Run(layers=layers)
        forwards = [run.forward(T, f"_{T}") for T in sizes for _ in range(2)]  # repeated forwards dedupe
        return build_model_graph(specs, forwards, model_name="synthetic", source_frontend=SRC), specs, run

    def test_folds_layers_and_symbolizes_shapes(self) -> None:
        result, _specs, _run = self.build()
        g = result.graph
        self.assertIsNotNone(g)
        self.assertEqual(g.validate(), [])
        self.assertEqual(result.report["errors"], [])
        self.assertEqual(result.report["compiled_token_counts"], [1, 2, 4])
        self.assertEqual([lg.repeat for lg in g.layer_groups], [3])
        self.assertEqual(sorted(g.symbolic_dims), ["B", "S_ctx", "S_new"])
        attn = next(n for n in g.nodes if n.op_type is OpType.ATTENTION)
        self.assertEqual(attn.inputs[0].shape, ["B*S_new", QH * D])
        lm = next(n for n in g.nodes if n.op_type is OpType.LM_HEAD)
        self.assertEqual(lm.inputs[0].shape, ["B", H])
        self.assertEqual(lm.attributes["flops"], f"{2 * V * H}*(B)")
        summary = result.report["summary"]
        self.assertEqual(summary["max_repeat"], 3)
        self.assertEqual(summary["layer_groups"][0]["op_counts"],
                         {"attention": 1, "elementwise": 3, "gemm": 4, "norm": 2})
        self.assertEqual(len(result.report["forwards"]), 3)  # one per compiled size

    def test_folded_and_unfolded_agree(self) -> None:
        result, _specs, run = self.build()
        folded, flat = result.graph, result.unfolded
        self.assertEqual(Counter(n.op_type for n in folded.expand_layer_groups().nodes),
                         Counter(n.op_type for n in flat.nodes))
        expected = sum(
            2.0 * r.shape[0] * (r.shape[1] if len(r.shape) > 1 else 1) for r in run.weights.values()
        )
        self.assertEqual(graph_summary(folded)["weight_bytes"], expected)
        self.assertEqual(graph_summary(flat)["weight_bytes"], expected)

    def test_single_size_stays_concrete_with_warning(self) -> None:
        result, _specs, _run = self.build(sizes=(4,))
        self.assertTrue(any("only one compiled size" in w for w in result.report["warnings"]))
        attn = next(n for n in result.graph.nodes if n.op_type is OpType.ATTENTION)
        self.assertEqual(attn.inputs[0].shape, [4, QH * D])

    def test_no_forward(self) -> None:
        result = build_model_graph({}, [], source_frontend=SRC)
        self.assertIsNone(result.graph)
        self.assertIn("no stitchable forward recorded", result.report["errors"])

    def test_compare_summaries(self) -> None:
        result, _specs, _run = self.build()
        s = graph_summary(result.graph)
        rows = compare_summaries(s, s)
        self.assertTrue(all(r["match"] for r in rows))
        other = dict(s, max_repeat=5)
        self.assertFalse(next(r for r in compare_summaries(s, other) if r["metric"] == "layer repeat")["match"])


class HelpersTest(unittest.TestCase):
    def test_symbolize_variants(self) -> None:
        def g(T: int, extra: int) -> SimGraph:
            return SimGraph(graph_id="g", nodes=[_node("n", OpType.GEMM, [_t("x", [T, 8])], [_t("y", [3 * T, extra])],
                                                       flops=16 * T)])

        merged, warnings = symbolize_variants({1: g(1, 5), 4: g(4, 7)})
        n = merged.nodes[0]
        self.assertEqual(n.inputs[0].shape, ["B*S_new", 8])
        self.assertEqual(n.outputs[0].shape, ["3*(B*S_new)", 7])  # 5 vs 7 is not k * tokens
        self.assertEqual(n.attributes["flops"], "16*(B*S_new)")
        self.assertTrue(any("vary across sizes" in w for w in warnings))
        _, warnings = symbolize_variants({1: g(1, 5), 2: SimGraph(graph_id="x")})
        self.assertTrue(any("differ structurally" in w for w in warnings))
        with self.assertRaises(ValueError):
            symbolize_variants({})

    def test_rebind_lm_head_rows(self) -> None:
        g = SimGraph(graph_id="g", nodes=[_node("lm", OpType.LM_HEAD, [_t("x", ["B*S_new", 8])],
                                                [_t("y", ["B*S_new", 4])], flops="64*(B*S_new)")])
        self.assertEqual(rebind_lm_head_rows(g), 1)
        self.assertEqual(g.nodes[0].inputs[0].shape, ["B", 8])
        self.assertEqual(g.nodes[0].attributes["flops"], "64*(B)")

    def test_split_forwards(self) -> None:
        calls = [FragmentCall(f, (), ()) for f in ["e", "a", "b", "e2", "a", "e", "b"]]
        frames = {"e": 1, "e2": 1, "a": 2, "b": 3}
        self.assertEqual([[c.fragment_id for c in f] for f in split_forwards(calls, frames)],
                         [["e", "a", "b"], ["e2", "a"], ["e", "b"]])
        self.assertEqual(split_forwards([], {}), [])
        unknown = split_forwards([FragmentCall("x", (), ()), FragmentCall("y", (), ()), FragmentCall("x", (), ())], {})
        self.assertEqual(len(unknown), 2)

    def test_is_stack_source(self) -> None:
        self.assertTrue(is_stack_source("L['___stack0']"))
        self.assertFalse(is_stack_source("L['hidden_states']"))
        self.assertFalse(is_stack_source(None))

    def test_round_trip(self) -> None:
        spec = make_specs(2)["qkv"]
        back = FragmentSpec.from_dict(json.loads(json.dumps(spec.to_dict())), spec.graph)
        self.assertEqual(back.to_dict(), spec.to_dict())
        call = FragmentCall("qkv", (TensorRef("a", (2, 3), "bf16", 2.0, "m"), None), (TensorRef("b", (1,), "int64"),))
        self.assertEqual(FragmentCall.from_dict(json.loads(json.dumps(call.to_dict()))), call)


class StitchCaptureDirTest(unittest.TestCase):
    """``runtime_hook.stitch_capture`` on a capture directory written without torch."""

    @staticmethod
    def _write_capture(root: Path, manifest: dict | None) -> None:
        from roofsim.frontends.runtime_hook import CALLS_NAME, MANIFEST_NAME

        specs = _all_specs()
        run = Run(layers=4)
        for T in (1, 2, 4):
            run.forward(T, f"_{T}")
        for fid, spec in specs.items():
            spec.graph.save(root / f"{fid}.simgraph.json")
            (root / f"{fid}.fragment.json").write_text(json.dumps(spec.to_dict()), encoding="utf-8")
        if manifest is not None:
            (root / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
        with open(root / CALLS_NAME, "w", encoding="utf-8") as f:
            for c in [*run.calls, FragmentCall("unknown_fragment", (), ())]:
                f.write(json.dumps(c.to_dict()) + "\n")

    def test_stitch_capture_writes_model_graph(self) -> None:
        from roofsim.frontends.runtime_hook import (
            MODEL_GRAPH_NAME,
            STITCH_REPORT_NAME,
            stitch_capture,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_capture(root, {
                "framework": "fwx", "source_frontend": "fwx_runtime_hook",
                "subgraphs": [{"index": 0, "status": "error", "file": None}],
            })
            report = stitch_capture(root, model_name="synthetic")
            self.assertEqual(report["errors"], [])
            self.assertEqual(report["framework"], "fwx")
            self.assertEqual(report["num_calls_dropped"], 1)
            self.assertEqual(report["num_fragments_failed"], 1)
            self.assertEqual(report["layer_groups"][0]["repeat"], 4)
            self.assertTrue((root / STITCH_REPORT_NAME).exists())
            graph = SimGraph.load(root / MODEL_GRAPH_NAME)
            self.assertEqual(graph.validate(), [])
            self.assertEqual(graph.graph_id, "fwx_online_model")
            self.assertEqual(graph.source_frontend, "fwx_runtime_hook")
            self.assertEqual(graph.model_name, "synthetic")

    def test_framework_comes_from_manifest_or_argument_never_a_default(self) -> None:
        from roofsim.frontends.runtime_hook import MODEL_GRAPH_NAME, stitch_capture

        with tempfile.TemporaryDirectory() as tmp:  # no manifest, no argument -> refuse
            root = Path(tmp)
            self._write_capture(root, None)
            with self.assertRaisesRegex(ValueError, "framework"):
                stitch_capture(root)
            # explicit argument; source_frontend derived from it
            report = stitch_capture(root, framework="fwy")
            self.assertEqual(report["framework"], "fwy")
            self.assertEqual(SimGraph.load(root / MODEL_GRAPH_NAME).source_frontend, "fwy_runtime_hook")
        with tempfile.TemporaryDirectory() as tmp:  # manifest framework only; argument wins
            root = Path(tmp)
            self._write_capture(root, {"framework": "fwx", "subgraphs": []})
            stitch_capture(root)
            self.assertEqual(SimGraph.load(root / MODEL_GRAPH_NAME).source_frontend, "fwx_runtime_hook")
            report = stitch_capture(root, framework="fwz", source_frontend="custom_src")
            self.assertEqual(report["framework"], "fwz")
            graph = SimGraph.load(root / MODEL_GRAPH_NAME)
            self.assertEqual((graph.graph_id, graph.source_frontend), ("fwz_online_model", "custom_src"))

    def test_stitcher_requires_source_frontend(self) -> None:
        with self.assertRaises(TypeError):
            build_model_graph({}, [])  # type: ignore[call-arg]


class LiveCaptureScriptTest(unittest.TestCase):
    """Safety checks of ``scripts/live_capture.py`` (nvidia-smi mocked; no GPU, no torch)."""

    def setUp(self) -> None:
        import live_capture

        self.lc = live_capture

    def _smi(self, apps: str):
        gpus = "0, GPU-aaa\n1, GPU-bbb\n"

        def fake(*args: str) -> str:
            return gpus if "--query-gpu=index,uuid" in args else apps

        return mock.patch.object(self.lc, "_nvidia_smi", side_effect=fake)

    def test_busy_gpu_is_refused(self) -> None:
        with self._smi("GPU-aaa, 1234\nGPU-bbb, 99\n"):
            self.assertEqual(self.lc.gpu_compute_pids(0), [1234])
            with self.assertRaises(self.lc.GpuBusyError):
                self.lc.require_idle_gpu(0)
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
                code = self.lc.main(["--model", "/nonexistent", "--gpu", "0", "--out", tmp])
            self.assertEqual(code, 3)

    def test_other_gpus_do_not_matter(self) -> None:
        with self._smi("GPU-bbb, 99\n"):
            self.lc.require_idle_gpu(0)
            with self.assertRaises(self.lc.GpuBusyError):
                self.lc.require_idle_gpu(1)
            with self.assertRaises(self.lc.GpuBusyError):
                self.lc.require_idle_gpu(7)  # unknown GPU index

    def test_argument_guards(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.lc.main(["--model", "m", "--gpu", "0", "--out", "o", "--port", "8000"]), 2)
            self.assertEqual(self.lc.main(["--model", "m", "--gpu", "0", "--out", "o", "--mem-fraction", "0.5"]), 2)
        self.assertNotEqual(self.lc.free_port(), 8000)

    def test_sitecustomize_is_valid_python(self) -> None:
        compile(self.lc.SITECUSTOMIZE, "sitecustomize.py", "exec")
        self.assertIn("make_roofsim_compile_backend", self.lc.SITECUSTOMIZE)


if __name__ == "__main__":
    unittest.main()
