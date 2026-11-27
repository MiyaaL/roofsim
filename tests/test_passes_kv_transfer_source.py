"""P->D ``kv_transfer`` source selection regressions (Issue #47).

The sharding pass must ship the KV cache of attention nodes that *declare* one:
a prefill-only attention without a KV cache (a ViT encoder gated to prefill)
must not hijack the choice and produce a 0-byte transfer.  Stdlib only.
"""

from __future__ import annotations

import copy
import itertools
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixtures import invariant_matrix as im  # noqa: E402
from passes_support import PRESETS, deployments, fixture_graphs, with_preset  # noqa: E402
from roofsim.cost import roofline  # noqa: E402
from roofsim.frontends.spec_builder import SpecGraphBuilder  # noqa: E402
from roofsim.ir import kv_cache  # noqa: E402
from roofsim.ir.simgraph import LayerGroup, OpType, SimGraph, SimNode, TensorMeta  # noqa: E402
from roofsim.passes import (
    lower_graph,  # noqa: E402
    sharding,  # noqa: E402
)

PD = "P-D"
#: Payload of ``mini_vlm``'s decoder KV cache at the canonical prefill point on ``main``.
MINI_VLM_KV_BYTES = 8_388_608


def t(name: str, shape: list, dtype: str = "bf16") -> TensorMeta:
    return TensorMeta(name=name, shape=list(shape), dtype=dtype)


def kv_node(graph: SimGraph) -> SimNode:
    kv = [n for n in graph.nodes if n.op_type is OpType.KV_TRANSFER]
    assert len(kv) == 1, [n.node_id for n in kv]
    return kv[0]


def gate_to_prefill(graph: SimGraph, group_id: str) -> SimGraph:
    out = SimGraph.from_dict(graph.to_dict())
    for group in out.layer_groups:
        if group.group_id == group_id:
            group.active_in_phases = ["prefill"]
    return out


def strip_kv_caches(graph: SimGraph) -> SimGraph:
    """Copy of ``graph`` where no attention declares a KV cache."""
    out = SimGraph.from_dict(graph.to_dict())
    for n in out.nodes:
        if n.op_type is OpType.ATTENTION:
            n.attributes["kv_cache_inputs"] = []
    return out


def encoder_decoder_graph(*, decoder_cache: bool = True) -> SimGraph:
    """Prefill-only cache-less encoder attention feeding a decoder attention."""
    dec_inputs = [t("dec_qkv", ["M", 384])]
    if decoder_cache:
        dec_inputs.append(t("dec_kv_cache", ["B", "S_ctx", 256]))
    b = (
        SpecGraphBuilder("enc_dec_kv", model_name="encoder + decoder")
        .add_layer_group(LayerGroup("enc_layer", repeat=3, stage="vision", active_in_phases=["prefill"]))
        .add_layer_group(LayerGroup("dec_layer", repeat=2, stage="decoder"))
        .add_node(SimNode("enc_qkv", OpType.GEMM, layer_group_id="enc_layer",
                          inputs=[t("x_enc", ["M", 128])], weights=[t("enc_qkv_w", [384, 128])],
                          outputs=[t("enc_qkv_out", ["M", 384])]))
        .add_node(SimNode("enc_attn", OpType.ATTENTION, layer_group_id="enc_layer",
                          inputs=[t("enc_qkv_out", ["M", 384])], outputs=[t("enc_attn_out", ["M", 128])],
                          attributes={"attention_kind": "mha", "num_q_heads": 2, "num_kv_heads": 2,
                                      "head_dim": 64, "causal": False}))
        .add_node(SimNode("proj", OpType.GEMM, inputs=[t("enc_attn_out", ["M", 128])],
                          weights=[t("proj_w", [128, 128])], outputs=[t("ctx", ["M", 128])]))
        .add_node(SimNode("dec_qkv", OpType.GEMM, layer_group_id="dec_layer",
                          inputs=[t("ctx", ["M", 128])], weights=[t("dec_qkv_w", [384, 128])],
                          outputs=[t("dec_qkv", ["M", 384])]))
        .add_node(SimNode("dec_attn", OpType.ATTENTION, layer_group_id="dec_layer",
                          inputs=dec_inputs, outputs=[t("dec_attn_out", ["M", 128])],
                          attributes={"attention_kind": "gqa", "num_q_heads": 2, "num_kv_heads": 2,
                                      "head_dim": 64, "causal": True}))
        .add_node(SimNode("dec_o", OpType.GEMM, layer_group_id="dec_layer",
                          inputs=[t("dec_attn_out", ["M", 128])], weights=[t("dec_o_w", [128, 128])],
                          outputs=[t("y", ["M", 128])]))
        .connect("enc_qkv", "enc_attn", tensor_name="enc_qkv_out")
        .connect("enc_attn", "proj", tensor_name="enc_attn_out")
        .connect("proj", "dec_qkv", tensor_name="ctx")
        .connect("dec_qkv", "dec_attn", tensor_name="dec_qkv")
        .connect("dec_attn", "dec_o", tensor_name="dec_attn_out")
    )
    g = b.build()
    g.symbolic_dims = {"M": "M", "B": "B", "S_ctx": "S_ctx"}
    return g


def lower_pd(graph: SimGraph, role: str = "prefill", preset: str = "none", **fusions) -> SimGraph:
    dep = with_preset(deployments()[PD], preset)
    dep["fusions"].update(fusions)
    return lower_graph(graph, dep, role)


def pd_payload_bytes(model: str, graph: SimGraph, preset: str = "none") -> float:
    r = im.simulate_cell(model, "B300", PD, "prefill", preset=preset, g=graph)
    kv = [o for o in im.iter_ops(r.op_results) if o.op_type == "kv_transfer"]
    assert len(kv) == 1
    return kv[0].comm_bytes


def legacy_selection():
    """Patch the pass back to the pre-#47 rule (every attention is a candidate)."""
    return mock.patch.object(sharding, "_declares_kv_cache", lambda node: True)


# --------------------------------------------------------------------------- #
# Helper relocation                                                           #
# --------------------------------------------------------------------------- #
class KvCacheHelperTests(unittest.TestCase):
    def test_cost_reexports_the_neutral_helper(self) -> None:
        self.assertIs(roofline.kv_cache_inputs, kv_cache.kv_cache_inputs)
        self.assertIn("kv_cache_inputs", roofline.__all__)

    def test_passes_do_not_import_cost(self) -> None:
        src = Path(sharding.__file__).read_text(encoding="utf-8")
        self.assertNotIn("roofsim.cost", src)


# --------------------------------------------------------------------------- #
# Issue reproduction                                                          #
# --------------------------------------------------------------------------- #
class IssueReproductionTests(unittest.TestCase):
    def test_gated_mini_vlm_ships_the_decoder_cache(self) -> None:
        g = gate_to_prefill(im.graph("mini_vlm"), "vit_layer")
        for role, preset in itertools.product(("prefill", "decode"), PRESETS):
            with self.subTest(role=role, preset=preset):
                kv = kv_node(lower_pd(g, role, preset))
                self.assertEqual(kv.attributes["kv_source_nodes"], ["dec_gqa_attn"])
                self.assertEqual(kv.attributes["kv_layers"], 2)
        for preset in PRESETS:
            with self.subTest(preset=preset, payload=True):
                self.assertEqual(pd_payload_bytes("mini_vlm", g, preset), MINI_VLM_KV_BYTES)

    def test_gated_payload_equals_ungated_payload(self) -> None:
        gated = im.graph("mini_vlm")  # vision groups prefill-only since #37
        self.assertTrue(im.prefill_only_groups(gated))
        ungated = SimGraph.from_dict(gated.to_dict())
        for group in ungated.layer_groups:
            group.active_in_phases = ["prefill", "decode"]
        self.assertEqual(pd_payload_bytes("mini_vlm", gated), MINI_VLM_KV_BYTES)
        self.assertEqual(pd_payload_bytes("mini_vlm", ungated), MINI_VLM_KV_BYTES)


class SpecGraphSourceTests(unittest.TestCase):
    def test_cache_less_prefill_only_encoder_is_not_the_source(self) -> None:
        g = encoder_decoder_graph()
        for role in ("prefill", "decode"):
            with self.subTest(role=role):
                out = lower_pd(g, role)
                self.assertEqual(out.validate(), [])
                kv = kv_node(out)
                self.assertEqual(kv.attributes["kv_source_nodes"], ["dec_attn"])
                self.assertEqual(kv.attributes["kv_layers"], 2)
                srcs = {e.src for e in out.edges if e.dst == kv.node_id}
                self.assertEqual(srcs, {"dec_attn"})
        self.assertGreater(pd_payload_bytes("mini_dense_gqa", g), 0.0)

    def test_no_cache_graph_keeps_legacy_selection(self) -> None:
        g = encoder_decoder_graph(decoder_cache=False)
        kv = kv_node(lower_pd(g))
        self.assertEqual(kv.attributes["kv_source_nodes"], ["enc_attn"])  # prefill-only preferred
        self.assertEqual(kv.attributes["kv_layers"], 3)
        with legacy_selection():
            legacy = lower_pd(g).to_dict()
        self.assertEqual(lower_pd(g).to_dict(), legacy)

    def test_prefill_only_preference_within_cache_declarers(self) -> None:
        """A prefill-only attention that *does* declare a cache stays preferred."""
        data = encoder_decoder_graph().to_dict()
        enc = next(n for n in data["nodes"] if n["node_id"] == "enc_attn")
        enc["inputs"].append(t("enc_kv_cache", ["B", "S_ctx", 256]).to_dict())
        kv = kv_node(lower_pd(SimGraph.from_dict(data)))
        self.assertEqual(kv.attributes["kv_source_nodes"], ["enc_attn"])
        self.assertEqual(kv.attributes["kv_layers"], 3)

    def test_explicit_empty_kv_cache_inputs_is_cache_less(self) -> None:
        g = encoder_decoder_graph()
        data = g.to_dict()
        enc = next(n for n in data["nodes"] if n["node_id"] == "enc_attn")
        enc["inputs"].append(t("enc_scratch", ["B", "S_ctx", 256]).to_dict())  # 3-D, but not a cache
        enc["attributes"]["kv_cache_inputs"] = []
        kv = kv_node(lower_pd(SimGraph.from_dict(data)))
        self.assertEqual(kv.attributes["kv_source_nodes"], ["dec_attn"])


class FusedSupernodeSourceTests(unittest.TestCase):
    def _fused(self, role: str = "prefill") -> SimGraph:
        groups = [
            {"group_id": "enc_fused", "member_node_ids": ["enc_qkv", "enc_attn"]},
            {"group_id": "dec_fused", "member_node_ids": ["dec_qkv", "dec_attn"]},
        ]
        return lower_pd(encoder_decoder_graph(), role, custom_fusion_groups=groups)

    def test_members_decide_cache_declaration(self) -> None:
        for role in ("prefill", "decode"):
            with self.subTest(role=role):
                out = self._fused(role)
                self.assertEqual(out.validate(), [])
                by_id = {n.node_id: n for n in out.nodes}
                kv = kv_node(out)
                (src,) = kv.attributes["kv_source_nodes"]
                self.assertIs(by_id[src].op_type, OpType.FUSED_SUPERNODE)
                members = [m["node_id"] for m in by_id[src].attributes["members"]]
                self.assertIn("dec_attn", members)
                self.assertNotIn("enc_attn", members)

    def test_declares_kv_cache_helper(self) -> None:
        out = self._fused()
        fused = {n.node_id: sharding._declares_kv_cache(n) for n in out.nodes
                 if n.op_type is OpType.FUSED_SUPERNODE}
        self.assertEqual(sorted(fused.values()), [False, True])
        plain = encoder_decoder_graph()
        by_id = {n.node_id: n for n in plain.nodes}
        self.assertFalse(sharding._declares_kv_cache(by_id["enc_attn"]))
        self.assertTrue(sharding._declares_kv_cache(by_id["dec_attn"]))
        self.assertFalse(sharding._declares_kv_cache(by_id["dec_qkv"]))


# --------------------------------------------------------------------------- #
# Fixtures: unchanged behaviour                                                #
# --------------------------------------------------------------------------- #
class FixtureRegressionTests(unittest.TestCase):
    def test_mini_mla_sparse_encoder_cache_still_the_source(self) -> None:
        for role, preset in itertools.product(("prefill", "decode"), PRESETS):
            with self.subTest(role=role, preset=preset):
                kv = kv_node(lower_pd(im.graph("mini_mla_sparse"), role, preset))
                self.assertEqual(kv.attributes["kv_source_nodes"], ["enc_mla_attn"])

    def test_no_cache_fixtures_keep_legacy_lowering(self) -> None:
        for name, graph in fixture_graphs().items():
            g = strip_kv_caches(graph)
            for role, preset in itertools.product(("prefill", "decode"), PRESETS):
                with self.subTest(graph=name, role=role, preset=preset):
                    with legacy_selection():
                        legacy = lower_pd(g, role, preset).to_dict()
                    self.assertEqual(lower_pd(g, role, preset).to_dict(), legacy)

    def test_fixture_matrix_against_legacy_selection(self) -> None:
        """4 fixtures x 4 presets x {TP, EP, P-D prefill, P-D decode} = 64 lowerings.

        Lowerings are byte-identical to the pre-#47 rule except that, on P-D, a
        cache-less attention (``mini_mla_sparse.enc_swa_attn``, ``mini_vlm.vit_attn``)
        is no longer a ``kv_source_nodes`` entry: ``kv_layers`` follows the new
        sources and the control edges into the transfer follow them too.  Since
        #37 gates ``mini_vlm``'s ViT to prefill, the legacy rule picked *only*
        ``vit_attn`` there (the #47 defect), so the source is replaced by the
        cache-declaring ``dec_gqa_attn`` rather than narrowed.  Nothing else moves.
        """
        graphs = im.MODELS
        combos = identical = 0
        for model in graphs:
            g = im.graph(model)
            for dname, dep in deployments().items():
                for preset, role in itertools.product(PRESETS, dep["roles"]):
                    combos += 1
                    d = with_preset(dep, preset)
                    new = lower_graph(g, d, role).to_dict()
                    with legacy_selection():
                        old = lower_graph(g, d, role).to_dict()
                    if new == old:
                        identical += 1
                        continue
                    with self.subTest(model=model, deployment=dname, preset=preset, role=role):
                        self.assertEqual(dname, PD)
                        self._assert_only_cache_less_sources_dropped(g, old, new)
        self.assertEqual(combos, 64)
        self.assertEqual(identical, 48)  # the 16 others: mla_sparse / vlm on P-D

    def _assert_only_cache_less_sources_dropped(self, g: SimGraph, old: dict, new: dict) -> None:
        by_id = {n.node_id: n for n in g.nodes}
        kv_old = next(n for n in old["nodes"] if n["op_type"] == "kv_transfer")
        kv_new = next(n for n in new["nodes"] if n["op_type"] == "kv_transfer")
        old_src = set(kv_old["attributes"]["kv_source_nodes"])
        new_src = set(kv_new["attributes"]["kv_source_nodes"])
        dropped, added = old_src - new_src, new_src - old_src
        self.assertTrue(dropped)
        self.assertTrue(new_src)
        for nid in dropped:
            self.assertFalse(roofline.kv_cache_inputs(by_id[nid]), nid)
        for nid in new_src:
            self.assertTrue(roofline.kv_cache_inputs(by_id[nid]), nid)
        repeat = {lg.group_id: lg.repeat for lg in g.layer_groups}
        self.assertEqual(
            kv_new["attributes"]["kv_layers"],
            sum(repeat[by_id[nid].layer_group_id] for nid in new_src),
        )
        # normalise: undo the documented differences, then everything must match
        norm = copy.deepcopy(old)
        kv_norm = next(n for n in norm["nodes"] if n["op_type"] == "kv_transfer")
        kv_norm["attributes"]["kv_source_nodes"] = kv_new["attributes"]["kv_source_nodes"]
        kv_norm["attributes"]["kv_layers"] = kv_new["attributes"]["kv_layers"]

        def control_into_kv(e: dict, srcs: set) -> bool:
            return e["src"] in srcs and e["dst"] == kv_new["node_id"] and e["edge_kind"] == "control"

        norm["edges"] = [e for e in norm["edges"] if not control_into_kv(e, dropped)]
        norm_rest = [e for e in norm["edges"] if not control_into_kv(e, added)]
        new_rest = [e for e in new["edges"] if not control_into_kv(e, added)]
        self.assertEqual(
            sorted(e["src"] for e in new["edges"] if control_into_kv(e, added)), sorted(added)
        )
        norm["edges"], new_cmp = norm_rest, {**new, "edges": new_rest}
        self.assertEqual(norm, new_cmp)

    def test_fixture_pd_payload_bytes_unchanged(self) -> None:
        """P-D payloads match the pre-#47 rule, except gated ``mini_vlm`` (#37).

        With its ViT gated to prefill, the legacy rule shipped the cache-less
        ``vit_attn`` (0 bytes, the #47 defect); the decoder cache is shipped now.
        """
        for model, preset in itertools.product(im.MODELS, PRESETS):
            with self.subTest(model=model, preset=preset):
                new = pd_payload_bytes(model, im.graph(model), preset)
                with legacy_selection():
                    old = im.simulate_cell(model, "B300", PD, "prefill", preset=preset,
                                           g=SimGraph.from_dict(im.graph(model).to_dict()))
                old_kv = [o for o in im.iter_ops(old.op_results) if o.op_type == "kv_transfer"][0]
                self.assertGreater(new, 0.0)
                if model == "mini_vlm":
                    self.assertEqual(new, MINI_VLM_KV_BYTES)
                    self.assertEqual(old_kv.comm_bytes, 0.0)
                else:
                    self.assertEqual(new, old_kv.comm_bytes)


if __name__ == "__main__":
    unittest.main()
