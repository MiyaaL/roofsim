"""TP residual-add detection regressions (Issue #43).

The TP sharding pass inserts an ``all_reduce`` on the block branch feeding each
residual add.  Elementwise ops that merely read a model input (rotary embedding
+ int64 ``positions``), write a KV buffer (``copy_``), recombine head halves
(``cat``) or cast to a reference (``type_as``) are *not* residual adds and must
not get one.  Stdlib only.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixtures import parallelism_matrix as pm  # noqa: E402
from roofsim.frontends.spec_builder import SpecGraphBuilder  # noqa: E402
from roofsim.ir.simgraph import LayerGroup, OpType, SimEdge, SimGraph, SimNode, TensorMeta  # noqa: E402
from roofsim.passes.pipeline import lower_graph  # noqa: E402
from roofsim.passes.sharding import _residual_split  # noqa: E402

M = "M"
H = 256


def t(name: str, shape: list, dtype: str = "bf16") -> TensorMeta:
    return TensorMeta(name=name, shape=list(shape), dtype=dtype)


def tp_all_reduces(graph: SimGraph) -> list[SimNode]:
    return [
        n
        for n in graph.nodes
        if n.op_type is OpType.COLLECTIVE
        and n.attributes.get("collective_kind") == "all_reduce"
        and n.attributes.get("parallelism") == "tp"
    ]


def reduced_sources(graph: SimGraph) -> list[str]:
    """Producer of each TP all_reduce's payload, in node order."""
    out = []
    for n in tp_all_reduces(graph):
        out.extend(e.src for e in graph.edges if e.dst == n.node_id)
    return out


def lower_tp(graph: SimGraph) -> SimGraph:
    return lower_graph(graph, pm.build_tp_deployment(), "worker")


def node(nid, op, ins, outs, *, group=None, weights=None, **attrs) -> SimNode:
    return SimNode(nid, op, layer_group_id=group, inputs=ins, outputs=outs, weights=weights or [],
                   attributes=attrs)


def gemm(nid, x, n_in, n_out, out, *, group=None) -> SimNode:
    return node(nid, OpType.GEMM, [t(x, [M, n_in])], [t(out, [M, n_out])], group=group,
                weights=[t(f"{nid}_w", [n_out, n_in])])


# --------------------------------------------------------------------------- #
# Issue reproduction                                                          #
# --------------------------------------------------------------------------- #
class IssueReproductionTests(unittest.TestCase):
    def _repro(self) -> SimGraph:
        g = SimGraph(graph_id="rope_repro", symbolic_dims={"M": "M"}, layer_groups=[LayerGroup("blk", repeat=2)])
        g.nodes = [
            SimNode("qkv", OpType.GEMM, layer_group_id="blk", inputs=[t("x", [M, 256])],
                    weights=[t("w", [384, 256])], outputs=[t("qkv", [M, 384])]),
            SimNode("rope", OpType.ELEMENTWISE, layer_group_id="blk",
                    inputs=[t("qkv", [M, 384]), t("positions", [M], "int64")],
                    outputs=[t("qk_rot", [M, 384])], attributes={"elementwise_kind": "rope"}),
        ]
        g.edges = [SimEdge("qkv", "rope", tensor_name="qkv")]
        return g

    def test_rope_reading_positions_gets_no_all_reduce(self) -> None:
        low = lower_tp(self._repro())
        self.assertEqual([(n.node_id, n.attributes.get("collective_kind"))
                          for n in low.nodes if n.op_type is OpType.COLLECTIVE], [])

    def test_rope_is_not_a_residual(self) -> None:
        g = self._repro()
        self.assertEqual(_residual_split(g, g.nodes[1]), ([], set()))

    def test_positions_with_matching_float_shape_but_no_producer_still_excluded(self) -> None:
        # a model input never qualifies, whatever its dtype / shape
        g = self._repro()
        g.nodes[1].inputs[1] = t("positions", [M, 384], "fp32")
        self.assertEqual(tp_all_reduces(lower_tp(g)), [])


# --------------------------------------------------------------------------- #
# Residual classification unit tests                                          #
# --------------------------------------------------------------------------- #
class ResidualSplitTests(unittest.TestCase):
    def _block(self, skip_dtype: str = "bf16", skip_shape: list | None = None, deliver_skip: bool = True,
               group_of_add: str | None = "blk") -> SimGraph:
        """embed -> norm -> up -> act -> down -> add(stream, down)."""
        b = SpecGraphBuilder("residual_unit").add_layer_group(LayerGroup("blk", repeat=1))
        if group_of_add and group_of_add != "blk":
            b.add_layer_group(LayerGroup(group_of_add, repeat=1))
        skip = t("hidden", skip_shape or [M, H], skip_dtype)
        b.add_node(node("embed", OpType.EMBEDDING, [t("ids", [M], "int64")], [skip],
                        weights=[t("emb", ["V", H])]))
        b.add_node(node("norm", OpType.NORM, [skip], [t("normed", [M, H])], group="blk"))
        b.add_node(gemm("up", "normed", H, 512, "up_out", group="blk"))
        b.add_node(node("act", OpType.ACTIVATION, [t("up_out", [M, 512])], [t("act_out", [M, 512])], group="blk"))
        b.add_node(gemm("down", "act_out", 512, H, "down_out", group="blk"))
        b.add_node(node("add", OpType.ELEMENTWISE, [skip, t("down_out", [M, H])], [t("out", [M, H])],
                        group=group_of_add, elementwise_kind="add"))
        b.connect("embed", "norm", tensor_name="hidden").connect("norm", "up", tensor_name="normed")
        b.connect("up", "act", tensor_name="up_out").connect("act", "down", tensor_name="act_out")
        b.connect("down", "add", tensor_name="down_out")
        if deliver_skip:
            b.connect("embed", "add", tensor_name="hidden")
        return b.build()

    def _split(self, g: SimGraph) -> tuple[list[str], set[str]]:
        add = next(n for n in g.nodes if n.node_id == "add")
        branches, skips = _residual_split(g, add)
        return [e.src for e in branches], skips

    def test_delivered_skip(self) -> None:
        self.assertEqual(self._split(self._block()), (["down"], {"embed"}))
        self.assertEqual(reduced_sources(lower_tp(self._block())), ["down"])

    def test_undelivered_skip_produced_by_ancestor(self) -> None:
        # layer-template folding: the stream is not delivered by an in-edge
        g = self._block(deliver_skip=False)
        self.assertEqual(self._split(g), (["down"], {"embed"}))
        self.assertEqual(reduced_sources(lower_tp(g)), ["down"])

    def test_index_dtype_skip_never_qualifies(self) -> None:
        for dtype in ("int64", "int32", "int16", "uint8", "bool"):
            with self.subTest(dtype=dtype):
                g = self._block(skip_dtype=dtype)
                self.assertEqual(self._split(g), ([], set()))
                self.assertEqual(tp_all_reduces(lower_tp(g)), [])

    def test_shape_mismatched_skip_never_qualifies(self) -> None:
        g = self._block(skip_shape=[M])
        self.assertEqual(self._split(g), ([], set()))

    def test_add_in_other_layer_group_than_branch(self) -> None:
        # fused add+norm prologues are attributed to the *next* module's group
        g = self._block(group_of_add="next")
        self.assertEqual(reduced_sources(lower_tp(g)), ["down"])

    def test_non_elementwise_or_single_input_is_not_residual(self) -> None:
        g = self._block()
        for nid in ("norm", "down"):
            self.assertEqual(_residual_split(g, next(n for n in g.nodes if n.node_id == nid)), ([], set()))


# --------------------------------------------------------------------------- #
# Captured-style decoder (SGLang FX capture shapes)                           #
# --------------------------------------------------------------------------- #
def _captured_style_decoder(layers: int, *, mla: bool = False) -> SimGraph:
    """Unrolled decoder in the shape the FX frontend emits.

    Each layer: fused add+RMSNorm prologue (residual join, delivered skip) ->
    dtype ``to`` -> QKV GEMM -> rope(q, k, int64 positions) -> ``copy_`` of
    the rotated k into a slice of the GEMM output (KV-buffer write) ->
    rotate-half ``cat`` -> attention (undelivered KV cache) -> o_proj ->
    add prologue -> MLP (gate_up -> act -> down).  With ``mla`` the rope reads
    q from a q_b GEMM and k_pe from its upstream kv_a GEMM (different shapes).
    """
    b = SpecGraphBuilder("captured_style", model_name="CapturedStyle")
    b.add_node(node("embedding", OpType.EMBEDDING, [t("input_ids", [M], "int64")], [t("embedding", [M, H])],
                    weights=[t("embed_w", ["V", H])]))
    stream, stream_src = "embedding", "embedding"
    pending: tuple[str, str] | None = None  # (branch tensor, branch producer) awaiting the next join
    for i in range(layers):
        g = f"layer_{i}"
        b.add_layer_group(LayerGroup(g, repeat=1))

        def join(name: str, branch: tuple[str, str] | None, group: str = g) -> str:
            """Fused residual add + RMSNorm prologue: returns the new stream tensor."""
            nonlocal stream, stream_src
            if branch is None:  # first layer: no residual yet, just the norm
                b.add_node(node(name, OpType.NORM, [t(stream, [M, H])], [t(f"{name}_n", [M, H])], group=group))
                b.connect(stream_src, name, tensor_name=stream)
                return f"{name}_n"
            btensor, bsrc = branch
            b.add_node(node(f"{name}_prologue", OpType.ELEMENTWISE, [t(btensor, [M, H]), t(stream, [M, H])],
                            [t(f"{name}_sum", [M, H], "fp32")], group=group))
            b.connect(bsrc, f"{name}_prologue", tensor_name=btensor)
            b.connect(stream_src, f"{name}_prologue", tensor_name=stream)
            b.add_node(node(f"{name}_to", OpType.ELEMENTWISE, [t(f"{name}_sum", [M, H], "fp32")],
                            [t(f"{name}_res", [M, H])], group=group, elementwise_kind="to"))
            b.connect(f"{name}_prologue", f"{name}_to", tensor_name=f"{name}_sum")
            b.add_node(node(name, OpType.NORM, [t(f"{name}_res", [M, H])], [t(f"{name}_n", [M, H])], group=group))
            b.connect(f"{name}_to", name, tensor_name=f"{name}_res")
            stream, stream_src = f"{name}_res", f"{name}_to"
            return f"{name}_n"

        # ---- attention block ----
        normed = join(f"in_norm_{i}", pending)
        if mla:
            b.add_node(gemm(f"kv_a_{i}", normed, H, 80, f"kv_a_{i}_out", group=g))
            b.connect(f"in_norm_{i}", f"kv_a_{i}", tensor_name=normed)
            b.add_node(node(f"k_pe_{i}", OpType.ELEMENTWISE, [t(f"kv_a_{i}_out", [M, 80])],
                            [t(f"k_pe_{i}", [M, 1, 16])], group=g, elementwise_kind="slice"))
            b.connect(f"kv_a_{i}", f"k_pe_{i}", tensor_name=f"kv_a_{i}_out")
            b.add_node(node(f"q_b_{i}", OpType.GEMM, [t(f"kv_a_{i}_out", [M, 80])], [t(f"q_{i}", [M, 8, 16])],
                            group=g, weights=[t(f"q_b_{i}_w", [128, 80])]))
            b.connect(f"kv_a_{i}", f"q_b_{i}", tensor_name=f"kv_a_{i}_out")
            rope_ins = [(f"q_{i}", [M, 8, 16], f"q_b_{i}"), (f"k_pe_{i}", [M, 1, 16], f"k_pe_{i}")]
            qkv_src, qkv_name, qshape = f"q_b_{i}", f"q_{i}", [M, 8, 16]
        else:
            b.add_node(gemm(f"qkv_{i}", normed, H, 384, f"qkv_{i}_out", group=g))
            b.connect(f"in_norm_{i}", f"qkv_{i}", tensor_name=normed)
            rope_ins = [(f"qkv_{i}_out", [M, 384], f"qkv_{i}")]
            qkv_src, qkv_name, qshape = f"qkv_{i}", f"qkv_{i}_out", [M, 384]
        b.add_node(node(f"rope_{i}", OpType.ELEMENTWISE,
                        [t(n, s) for n, s, _ in rope_ins] + [t("positions", [M], "int64")],
                        [t(f"q_rot_{i}", qshape), t(f"k_rot_{i}", [M, 1, 16] if mla else [M, 64])],
                        group=g, elementwise_kind="rope"))
        for n, _, src in rope_ins:
            b.connect(src, f"rope_{i}", tensor_name=n)
        # copy_(slice of the GEMM output, rotated q): KV-buffer style in-place write
        b.add_node(node(f"copy_{i}", OpType.ELEMENTWISE, [t(qkv_name, qshape), t(f"q_rot_{i}", qshape)],
                        [t(f"copy_{i}", qshape)], group=g, elementwise_kind="copy"))
        b.connect(qkv_src, f"copy_{i}", tensor_name=qkv_name)
        b.connect(f"rope_{i}", f"copy_{i}", tensor_name=f"q_rot_{i}")
        # rotate-half cat(neg(x2), x1): output shape differs from its operands
        half = [M, 8, 8] if mla else [M, 192]
        b.add_node(node(f"neg_{i}", OpType.ELEMENTWISE, [t(f"copy_{i}", qshape)], [t(f"neg_{i}", half)],
                        group=g, elementwise_kind="neg"))
        b.connect(f"copy_{i}", f"neg_{i}", tensor_name=f"copy_{i}")
        # the x1 half is a view folded onto the edge (declared on the consumer only)
        b.add_node(node(f"cat_{i}", OpType.ELEMENTWISE, [t(f"neg_{i}", half), t(f"x1_{i}", half)],
                        [t(f"cat_{i}", qshape)], group=g, elementwise_kind="cat"))
        b.connect(f"neg_{i}", f"cat_{i}", tensor_name=f"neg_{i}")
        b.connect(f"copy_{i}", f"cat_{i}", tensor_name=f"x1_{i}")
        b.add_node(node(f"attn_{i}", OpType.ATTENTION,
                        [t(f"cat_{i}", qshape), t(f"kv_cache_{i}", ["B", "S_ctx", 128])],
                        [t(f"attn_{i}_out", [M, 128])], group=g, attention_kind="gqa"))
        b.connect(f"cat_{i}", f"attn_{i}", tensor_name=f"cat_{i}")
        b.add_node(gemm(f"o_proj_{i}", f"attn_{i}_out", 128, H, f"o_proj_{i}_out", group=g))
        b.connect(f"attn_{i}", f"o_proj_{i}", tensor_name=f"attn_{i}_out")
        # ---- MLP block ----
        normed = join(f"post_norm_{i}", (f"o_proj_{i}_out", f"o_proj_{i}"))
        b.add_node(gemm(f"gate_up_{i}", normed, H, 1024, f"gate_up_{i}_out", group=g))
        b.connect(f"post_norm_{i}", f"gate_up_{i}", tensor_name=normed)
        b.add_node(node(f"act_{i}", OpType.ACTIVATION, [t(f"gate_up_{i}_out", [M, 1024])],
                        [t(f"act_{i}_out", [M, 512])], group=g))
        b.connect(f"gate_up_{i}", f"act_{i}", tensor_name=f"gate_up_{i}_out")
        b.add_node(gemm(f"down_{i}", f"act_{i}_out", 512, H, f"down_{i}_out", group=g))
        b.connect(f"act_{i}", f"down_{i}", tensor_name=f"act_{i}_out")
        pending = (f"down_{i}_out", f"down_{i}")
    # final norm prologue joins the last MLP (ungrouped, like SGLang's ``norm``)
    normed = join("final_norm", pending, group=None)
    b.add_node(node("lm_head", OpType.LM_HEAD, [t(normed, [M, H])], [t("logits", [M, "V"])],
                    weights=[t("lm_w", ["V", H])]))
    b.connect("final_norm", "lm_head", tensor_name=normed)
    graph = b.build()
    graph.symbolic_dims = {"M": "M", "V": 1024, "B": "B", "S_ctx": "S_ctx"}
    return graph


class CapturedStyleDecoderTests(unittest.TestCase):
    def test_exactly_two_tp_all_reduces_per_layer(self) -> None:
        for layers in (1, 3):
            for mla in (False, True):
                with self.subTest(layers=layers, mla=mla):
                    low = lower_tp(_captured_style_decoder(layers, mla=mla))
                    self.assertEqual(len(tp_all_reduces(low)), 2 * layers)
                    expected = [s for i in range(layers) for s in (f"o_proj_{i}", f"down_{i}")]
                    self.assertEqual(sorted(reduced_sources(low)), sorted(expected))
                    self.assertEqual(low.validate(), [])

    def test_rope_and_rotate_half_are_not_residuals(self) -> None:
        for mla in (False, True):
            g = _captured_style_decoder(2, mla=mla)
            for n in g.nodes:
                if n.attributes.get("elementwise_kind") in ("rope", "cat"):
                    with self.subTest(mla=mla, node=n.node_id):
                        self.assertEqual(_residual_split(g, n), ([], set()))

    def test_no_all_reduce_feeds_rope_copy_or_cat(self) -> None:
        # ``copy_(qkv_slice, rotated)`` is topologically a join (the GEMM output
        # feeds rope and bypasses it), but its branch holds no TP compute.
        for mla in (False, True):
            low = lower_tp(_captured_style_decoder(2, mla=mla))
            kinds = {n.node_id: n.attributes.get("elementwise_kind") for n in low.nodes}
            ar_ids = {n.node_id for n in tp_all_reduces(low)}
            fed = {kinds[e.dst] for e in low.edges if e.src in ar_ids}
            with self.subTest(mla=mla):
                self.assertFalse(fed & {"rope", "copy", "cat"}, fed)

    def test_lowering_is_idempotent(self) -> None:
        dep = pm.build_tp_deployment()
        low = lower_graph(_captured_style_decoder(2, mla=True), dep, "worker")
        self.assertEqual(lower_graph(low, dep, "worker").to_dict(), low.to_dict())


if __name__ == "__main__":
    unittest.main()
