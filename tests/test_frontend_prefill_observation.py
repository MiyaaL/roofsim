"""Observing the prefill forward in a live capture (M4-01d, Issue #73).

Three framework-neutral pieces, all torch-free except the torch-gated
observer tests:

* dynamic-shape fragments: one compile serving every token count carries
  Dynamo symbols in its shapes; the stitcher binds them per call, so the
  stitched forward is concrete and the existing across-forward symbolization
  applies unchanged;
* phase labelling: a forward whose ``lm_head`` computes fewer rows than it has
  tokens is a prefill; equal counts are a decode; a graph without ``lm_head``
  uses the workload's decode width;
* the eager-forward observer a runtime compile-hook can install on the module
  whose forward it compiled, armed after warm-up.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from roofsim.frontends.fragment_stitch import (  # noqa: E402
    FragmentCall,
    FragmentSpec,
    OutputSpec,
    PlaceholderSpec,
    TensorRef,
    bind_value,
    build_model_graph,
    call_symbol_binding,
    forward_phase,
    lm_head_rows,
    rebind_lm_head_rows,
    stitch_forward,
    symbolize_lm_head_rows,
    symbolize_variants,
)
from roofsim.ir.simgraph import OpType, SimGraph, SimNode, TensorMeta  # noqa: E402

try:  # the observer itself is torch code; the stitcher is not
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover - stdlib-only gate
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

H, QH, D, V, B = 64, 4, 16, 256, 2
SRC = "test_runtime_hook"


def _t(name: str, shape: list, dtype: str = "bf16") -> TensorMeta:
    return TensorMeta(name=name, shape=list(shape), dtype=dtype)


def _node(nid: str, op: OpType, inputs: list[TensorMeta], outputs: list[TensorMeta],
          weights: list[TensorMeta] | None = None, **attrs) -> SimNode:
    return SimNode(node_id=nid, op_type=op, name=nid, inputs=inputs, weights=weights or [], outputs=outputs,
                   attributes=dict(attrs))


def _ref(key: str, shape: list, dtype: str = "bf16") -> TensorRef:
    return TensorRef(key=key, shape=tuple(shape), dtype=dtype, bytes_per_elem=2.0)


def _act(name: str) -> PlaceholderSpec:
    return PlaceholderSpec(name=name, kind="activation", local=True)


def _w(name: str, key: str) -> PlaceholderSpec:
    return PlaceholderSpec(name=name, kind="weight", weight_key=key, local=False)


def _spec(fid: str, frame: int, placeholders: list[PlaceholderSpec], nodes: list[SimNode],
          outputs: list[OutputSpec], node_inputs: dict) -> FragmentSpec:
    return FragmentSpec(fragment_id=fid, graph=SimGraph(graph_id=fid, source_frontend=SRC, nodes=nodes),
                        placeholders=placeholders, outputs=outputs, node_inputs=node_inputs, frame_id=frame,
                        num_fx_nodes=len(nodes))


def _dynamic_specs(symbol: str = "s72", *, head_rows: int | str = B,
                   suffix: str = "") -> dict[str, FragmentSpec]:
    """A forward compiled once for every size: the token axis is Dynamo's ``symbol``."""
    s = symbol

    def spec(fid: str, frame: int, placeholders, nodes, outputs, node_inputs) -> FragmentSpec:
        return _spec(fid, frame, placeholders, nodes, outputs, node_inputs)

    return {
        f"embed{suffix}": spec(f"embed{suffix}", 1, [_act("ids"), _w("w", "embed.weight")],
                               [_node("emb", OpType.EMBEDDING, [_t("ids", [s], "int64")], [_t("emb", [s, H])],
                                      [_t("embed.weight", [V, H])])],
                               [OutputSpec(nodes=("emb",))], {"emb": [(0, "ids")]}),
        f"attn{suffix}": spec(f"attn{suffix}", 2, [_act("x"), _w("wq", "q_proj.weight")],
                              [_node("q", OpType.GEMM, [_t("x", [s, H])], [_t("q", [s, QH * D])],
                                     [_t("q_proj.weight", [QH * D, H])]),
                               _node("a", OpType.ATTENTION, [_t("q", [s, QH, D])], [_t("o", [s, QH * D])])],
                              [OutputSpec(nodes=("a",))],
                              {"q": [(0, "x")], "a": [(0, "q")]}),
        f"head{suffix}": spec(f"head{suffix}", 3, [_act("x"), _w("w", "lm_head.weight")],
                              [_node("lm", OpType.LM_HEAD, [_t("x", [s, H])], [_t("vocab", [head_rows, V])],
                                     [_t("lm_head.weight", [V, H])],
                                     flops=2 * (head_rows if isinstance(head_rows, int) else B) * V * H)],
                              [OutputSpec(nodes=("lm",))], {"lm": [(0, "x")]}),
    }


def _dynamic_run(sizes: tuple[int, ...], head_rows=None) -> tuple[dict[str, FragmentSpec], list[list[FragmentCall]]]:
    """Forwards captured for ``sizes`` tokens.

    Without ``head_rows`` every size shares one dynamic-shape compile.
    ``head_rows(i)`` builds one compile per size instead, for captures whose
    ``lm_head`` row count was compiled with the shapes (a decode capture:
    rows == tokens).
    """
    specs: dict[str, FragmentSpec] = {}
    forwards = []
    for i, T in enumerate(sizes):
        suffix = "" if head_rows is None else f"_{T}"
        rows = B if head_rows is None else head_rows(i)
        specs.update(_dynamic_specs(head_rows=rows, suffix=suffix))
        ids = _ref(f"ids{T}", [T], "int64")
        emb = _ref(f"emb{T}", [T, H])
        o = _ref(f"o{T}", [T, QH * D])
        forwards.append([
            FragmentCall(f"embed{suffix}", (ids, _ref("w_e", [V, H])), (emb,)),
            FragmentCall(f"attn{suffix}", (emb, _ref("w_q", [QH * D, H])), (o,)),
            FragmentCall(f"head{suffix}", (o, _ref("w_l", [V, H])), (_ref(f"logits{T}", [rows, V]),)),
        ])
    return specs, forwards


class SymbolBindingTest(unittest.TestCase):
    def test_bind_value(self) -> None:
        binding = {"s0": 12, "s1": 5}
        self.assertEqual(bind_value("s0", binding), 12)
        self.assertEqual(bind_value("s0 * s1", binding), 60)
        self.assertEqual(bind_value("2*(s0) + 1", binding), 25)
        self.assertEqual(bind_value("s0 // s1", binding), 2)
        self.assertEqual(bind_value("s0 / 4", binding), 3)  # exact division only
        self.assertEqual(bind_value("s0 / 7", binding), "12 / 7")
        self.assertEqual(bind_value("B*S_new", binding), "B*S_new")  # step symbols untouched
        self.assertEqual(bind_value("s0 + n", binding), "12 + n")  # not fully bound
        self.assertEqual(bind_value(7, binding), 7)
        self.assertEqual(bind_value("s0", {"s0": 0}), 0)

    def test_call_symbol_binding_uses_runtime_shapes(self) -> None:
        specs = _dynamic_specs()
        call = FragmentCall("attn", (_ref("x", [9, H]), _ref("wq", [QH * D, H])), (_ref("o", [9, QH * D]),))
        self.assertEqual(call_symbol_binding(specs["attn"], call), {"s72": 9})

    def test_conflicting_observations_leave_the_symbol_unbound(self) -> None:
        spec = FragmentSpec(
            fragment_id="f", graph=SimGraph(graph_id="f", source_frontend=SRC, nodes=[
                _node("n", OpType.ELEMENTWISE, [_t("a", ["s0", H]), _t("b", ["s0", H])], [_t("c", ["s0", H])]),
            ]),
            placeholders=[_act("a"), _act("b")], outputs=[OutputSpec(nodes=("n",))],
            node_inputs={"n": [(0, "a"), (1, "b")]}, frame_id=None, num_fx_nodes=1)
        call = FragmentCall("f", (_ref("a", [4, H]), _ref("b", [6, H])), (_ref("c", [4, H]),))
        self.assertEqual(call_symbol_binding(spec, call), {})

    def test_stitched_dynamic_fragment_is_concrete(self) -> None:
        specs = _dynamic_specs()
        emb_out = _ref("emb", [7, H])
        o_out = _ref("o", [7, QH * D])
        calls = [FragmentCall("embed", (_ref("ids", [7], "int64"), _ref("w_e", [V, H])), (emb_out,)),
                 FragmentCall("attn", (emb_out, _ref("w_q", [QH * D, H])), (o_out,)),
                 FragmentCall("head", (o_out, _ref("w_l", [V, H])), (_ref("logits", [B, V]),))]
        stitched = stitch_forward(specs, calls, source_frontend=SRC)
        g = stitched.graph
        self.assertEqual(g.validate(), [])
        self.assertEqual(stitched.scale, 7)
        dims = {d for n in g.nodes for t in [*n.inputs, *n.outputs] for d in t.shape}
        self.assertNotIn("s72", dims, "Dynamo symbols must not leak into the stitched graph")
        attn = next(n for n in g.nodes if n.op_type is OpType.ATTENTION)
        self.assertEqual(attn.inputs[0].shape, [7, QH, D])
        lm = next(n for n in g.nodes if n.op_type is OpType.LM_HEAD)
        self.assertEqual(lm.outputs[0].shape, [B, V])


def _graph(tokens: int | None, logit_rows: int | str, *, flops: int | None = None) -> SimGraph:
    """One ``lm_head`` over a token-major hidden state.

    ``tokens=None`` means an already-symbolized graph (``"B*S_new"``) whose
    logits rows are the symbolic batch ``"B"``.
    """
    x = _t("x", ["B*S_new" if tokens is None else tokens, H])
    rows = "B" if tokens is None else logit_rows
    if flops is None:
        flops = "2*rows*V*H" if isinstance(rows, str) else 2 * rows * V * H
    return SimGraph(graph_id="g", source_frontend=SRC,
                    nodes=[_node("lm", OpType.LM_HEAD, [x], [_t("vocab", [rows, V])], flops=flops)])


class PhaseTest(unittest.TestCase):
    def test_lm_head_rows_reads_the_output(self) -> None:
        # The projection may receive every token's hidden state and select rows inside.
        g = _graph(17, 3)
        self.assertEqual(lm_head_rows(g), [3])
        self.assertEqual(g.nodes[0].inputs[0].shape, [17, H])

    def test_forward_phase(self) -> None:
        self.assertEqual(forward_phase(_graph(17, 3), 17), "prefill")
        self.assertEqual(forward_phase(_graph(4, 4), 4), "decode")
        self.assertEqual(forward_phase(_graph(1, 1), 1), "decode")
        self.assertEqual(forward_phase(_graph(None, B), None), "unknown")
        no_head = SimGraph(graph_id="g", source_frontend=SRC,
                           nodes=[_node("n", OpType.NORM, [_t("x", [32, H])], [_t("y", [32, H])])])
        self.assertEqual(forward_phase(no_head, 32), "unknown")
        self.assertEqual(forward_phase(no_head, 32, decode_max_tokens=4), "prefill")
        self.assertEqual(forward_phase(no_head, 3, decode_max_tokens=4), "decode")

    def test_symbolize_lm_head_rows(self) -> None:
        # Same structure captured decoding 1 and 4 sequences (10 / 33 tokens):
        # rows and FLOPs are k * sequences, not k * tokens.
        variants = [_graph(10, 1), _graph(33, 4)]
        graph, warnings = symbolize_variants(dict(zip((10, 33), variants, strict=True)))
        self.assertTrue(any("lm_head" in w for w in warnings), warnings)  # kept concrete until now
        self.assertEqual(symbolize_lm_head_rows(graph, variants), 2)
        lm = graph.nodes[0]
        self.assertEqual(lm.inputs[0].shape, ["B*S_new", H])
        self.assertEqual(lm.outputs[0].shape, ["B", V])
        self.assertEqual(lm.attributes["flops"], f"{2 * V * H}*(B)")
        # a single capture stays concrete
        self.assertEqual(symbolize_lm_head_rows(_graph(4, B), [_graph(4, B)]), 0)
        # a value that is not k * rows stays concrete (only the rows themselves are rewritten)
        odd = [_graph(10, 1, flops=1000), _graph(33, 4, flops=1001)]
        odd_graph, _ = symbolize_variants(dict(zip((10, 33), odd, strict=True)))
        self.assertEqual(symbolize_lm_head_rows(odd_graph, odd), 1)
        self.assertEqual(odd_graph.nodes[0].outputs[0].shape, ["B", V])
        self.assertEqual(odd_graph.nodes[0].attributes["flops"], 1001)

    def test_rebind_lm_head_rows_inputs_flag(self) -> None:
        prefill = _graph(None, B)
        self.assertEqual(rebind_lm_head_rows(prefill, inputs=False), 1)
        self.assertEqual(prefill.nodes[0].inputs[0].shape, ["B*S_new", H])  # every token's hidden state
        self.assertEqual(prefill.nodes[0].outputs[0].shape, ["B", V])
        decode = _graph(None, B)
        self.assertEqual(rebind_lm_head_rows(decode), 1)
        self.assertEqual(decode.nodes[0].inputs[0].shape, ["B", H])


class ModelGraphPhaseTest(unittest.TestCase):
    def test_dynamic_capture_is_symbolized_across_sizes(self) -> None:
        specs, forwards = _dynamic_run((10, 33))
        result = build_model_graph(specs, forwards, model_name="dyn", source_frontend=SRC)
        self.assertEqual(result.report["errors"], [])
        g = result.graph
        self.assertEqual(g.validate(), [])
        # S_ctx appears only where a graph-break attention declares the KV cache;
        # this capture traces attention as one op, like a runtime's fused kernel.
        self.assertEqual(sorted(g.symbolic_dims), ["B", "S_new"])
        attn = next(n for n in g.nodes if n.op_type is OpType.ATTENTION)
        self.assertEqual(attn.inputs[0].shape, ["B*S_new", QH, D])
        self.assertEqual(result.report["compiled_token_counts"], [10, 33])

    def test_prefill_forwards_are_labelled_and_keep_the_token_axis_on_lm_head(self) -> None:
        specs, forwards = _dynamic_run((10, 33))
        result = build_model_graph(specs, forwards, source_frontend=SRC)
        report = result.report
        self.assertEqual(report["phases"], {"prefill": [10, 33]})
        self.assertEqual(report["model_graph_phases"], ["prefill"])
        self.assertTrue(all(f["phase"] == "prefill" for f in report["forwards"]))
        lm = next(n for n in result.graph.nodes if n.op_type is OpType.LM_HEAD)
        self.assertEqual(lm.inputs[0].shape, ["B*S_new", H])
        self.assertEqual(lm.outputs[0].shape, [B, V])  # identical batch in every capture: concrete
        self.assertEqual(lm.attributes["flops"], 2 * B * V * H)
        self.assertFalse(any("vary across sizes" in w for w in report["warnings"]), report["warnings"])

    def test_decode_forwards_rebind_the_lm_head_input(self) -> None:
        # decode: one position per sequence, so the compiled logits rows equal the token count
        specs, forwards = _dynamic_run((1, 2, 4), head_rows=lambda i: (1, 2, 4)[i])
        result = build_model_graph(specs, forwards, source_frontend=SRC)
        self.assertEqual(result.report["phases"], {"decode": [1, 2, 4]})
        lm = next(n for n in result.graph.nodes if n.op_type is OpType.LM_HEAD)
        self.assertEqual(lm.inputs[0].shape, ["B", H])

    def test_without_lm_head_decode_width_decides(self) -> None:
        specs = _dynamic_specs()
        specs.pop("head")  # logits computed outside the compiled forward
        forwards = []
        for T in (2, 30):
            emb = _ref(f"emb{T}", [T, H])
            forwards.append([FragmentCall("embed", (_ref(f"ids{T}", [T], "int64"), _ref("w_e", [V, H])), (emb,)),
                             FragmentCall("attn", (emb, _ref("w_q", [QH * D, H])), (_ref(f"o{T}", [T, QH * D]),))])
        result = build_model_graph(specs, forwards, source_frontend=SRC, decode_max_tokens=2)
        self.assertEqual(result.report["phases"], {"decode": [2], "prefill": [30]})
        self.assertFalse(any(n.op_type is OpType.LM_HEAD for n in result.graph.nodes))

    def test_prefill_and_decode_captures_are_reported_per_forward(self) -> None:
        specs, forwards = _dynamic_run((8,), head_rows=lambda i: 3)  # 3 sampled rows from 8 tokens
        repeated = [[FragmentCall(c.fragment_id, c.inputs, c.outputs) for c in forwards[0]], forwards[0]]
        result = build_model_graph(specs, repeated, source_frontend=SRC)
        self.assertEqual(result.report["phases"], {"prefill": [8]})
        self.assertEqual({f["scale"]: f["phase"] for f in result.report["forwards"]}, {8: "prefill"})


@unittest.skipUnless(HAS_TORCH, "torch required for the eager-forward observer")
class EagerForwardObserverTest(unittest.TestCase):
    def setUp(self) -> None:
        from roofsim.frontends.runtime_hook import (
            EagerForwardObserver,
            compiled_module,
            observe_eager_forward,
        )

        self.EagerForwardObserver = EagerForwardObserver
        self.compiled_module = compiled_module
        self.observe_eager_forward = observe_eager_forward

        class Block(torch.nn.Module):
            def forward(self, x):  # noqa: ANN001, ANN201 - test model
                return x * 2 + 1

        self.Block = Block

    @staticmethod
    def _compile_fn(calls: list) -> object:
        def compile_fn(fn, *, backend, dynamic):  # noqa: ANN001, ANN202 - mirrors torch.compile
            calls.append((backend, dynamic))

            def run(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
                return fn(*args, **kwargs)

            return run

        return compile_fn

    def test_compiled_module_follows_bound_forward_and_wrappers(self) -> None:
        m = self.Block()
        self.assertIs(self.compiled_module(m), m)
        self.assertIs(self.compiled_module(m.forward), m)
        self.assertIs(self.compiled_module(torch.no_grad()(m.forward)), m)
        self.assertIsNone(self.compiled_module(lambda x: x))

    def test_observes_bounded_calls_then_runs_original(self) -> None:
        m, calls, x = self.Block(), [], torch.arange(4.0)
        observer = self.observe_eager_forward(m, "backend", compile_fn=self._compile_fn(calls), max_calls=2)
        self.assertIsNotNone(observer)
        self.assertEqual(m(x).tolist(), [1.0, 3.0, 5.0, 7.0])
        self.assertEqual(calls, [("backend", False)])  # one static-shape compile
        m(x)  # second observed call reuses the compile
        self.assertEqual(len(calls), 1)
        self.assertEqual(observer.observed, 2)
        m(x)  # over the budget: original forward
        self.assertEqual(len(calls), 1)
        self.assertEqual(observer.errors, [])

    def test_arm_file_delays_observation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            arm = Path(tmp) / "observe.arm"
            status = Path(tmp) / "pid1-eager" / "observer.json"
            m, calls, x = self.Block(), [], torch.arange(3.0)
            observer = self.observe_eager_forward(m, "backend", compile_fn=self._compile_fn(calls), arm_file=arm,
                                                  status_file=status)
            m(x)
            self.assertEqual(calls, [])
            self.assertEqual(observer.observed, 0)
            arm.write_text("now\n", encoding="utf-8")
            m(x)
            self.assertEqual(len(calls), 1)
            self.assertEqual(json.loads(status.read_text(encoding="utf-8")),
                             {"observed": 1, "max_calls": 16, "errors": []})

    def test_compile_failure_falls_back_and_is_recorded(self) -> None:
        m, x = self.Block(), torch.arange(3.0)

        def broken(fn, *, backend, dynamic):  # noqa: ANN001, ANN202
            raise RuntimeError("dynamo cannot trace this")

        observer = self.observe_eager_forward(m, "backend", compile_fn=broken)
        self.assertEqual(m(x).tolist(), [1.0, 3.0, 5.0])
        self.assertEqual(observer.errors, ["RuntimeError: dynamo cannot trace this"])
        m(x)
        self.assertEqual(len(observer.errors), 1)  # gives up after the first failure

    def test_install_is_idempotent_and_uninstall_restores_forward(self) -> None:
        m = self.Block()
        first = self.observe_eager_forward(m, "b", compile_fn=self._compile_fn([]))
        second = self.observe_eager_forward(m, "b", compile_fn=self._compile_fn([]))
        self.assertIs(first, second)
        first.uninstall()
        self.assertNotIn("forward", m.__dict__)
        self.assertEqual(m(torch.arange(2.0)).tolist(), [1.0, 3.0])

    def test_calls_inside_dynamo_keep_the_original_forward(self) -> None:
        m, calls, x = self.Block(), [], torch.arange(3.0)
        self.observe_eager_forward(m, "b", compile_fn=self._compile_fn(calls))
        with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
            self.assertEqual(m(x).tolist(), [1.0, 3.0, 5.0])
        self.assertEqual(calls, [])


class LiveCapturePhaseReportTest(unittest.TestCase):
    def setUp(self) -> None:
        import live_capture

        self.lc = live_capture

    def test_capture_path(self) -> None:
        self.assertEqual(self.lc.capture_path("pid12-eager"), "eager_observer")
        self.assertEqual(self.lc.capture_path("pid12"), "runtime_compile")

    def test_phase_report(self) -> None:
        stitch = {
            "pid1": {"capture_path": "runtime_compile", "phases": {"decode": [1, 4]},
                     "model_graph_phases": ["decode"], "model_graph": "model.simgraph.json"},
            "pid1-eager": {"capture_path": "eager_observer", "phases": {"prefill": [12, 33]},
                           "model_graph_phases": ["prefill"], "model_graph": "model.simgraph.json"},
        }
        report = self.lc.phase_report(stitch)
        self.assertEqual(report["not_captured_live"], [])
        self.assertEqual(report["captured_live"]["prefill"],
                         {"capture_dirs": ["pid1-eager"], "capture_paths": ["eager_observer"],
                          "token_counts": [12, 33]})
        self.assertEqual(report["captured_live"]["decode"]["capture_paths"], ["runtime_compile"])
        self.assertEqual(report["model_graphs"]["pid1-eager"]["phases"], ["prefill"])

    def test_missing_phase_is_reported(self) -> None:
        report = self.lc.phase_report({"pid1": {"capture_path": "runtime_compile", "phases": {"decode": [1]},
                                                "model_graph_phases": ["decode"]}})
        self.assertEqual(report["not_captured_live"], ["prefill"])

    def test_observe_eager_defaults_and_hook_env(self) -> None:
        self.assertGreater(self.lc.FRAMEWORK_OBSERVE_EAGER["sglang"], 0)
        self.assertEqual(self.lc.FRAMEWORK_OBSERVE_EAGER["vllm"], 0)
        args = argparse.Namespace(framework="sglang", gpu=4, observe_eager=3)
        env = self.lc._child_env(args, Path("/tmp/out"), Path("/tmp/site"))
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "4")
        self.assertEqual(env["ROOFSIM_HOOK_OBSERVE_EAGER"], "3")
        self.assertEqual(env["ROOFSIM_HOOK_ARM_FILE"], self.lc.ARM_FILE)
        self.assertEqual(env["ROOFSIM_HOOK_EAGER_SUFFIX"], self.lc.EAGER_SUFFIX)

    def test_sitecustomize_installs_both_capture_paths(self) -> None:
        compile(self.lc.SITECUSTOMIZE, "sitecustomize.py", "exec")
        self.assertIn("observe_eager_forward", self.lc.SITECUSTOMIZE)
        self.assertIn("_roofsim_orig_compile", self.lc.SITECUSTOMIZE)  # real torch.compile, not the hook
        self.assertIn("ROOFSIM_HOOK_OBSERVE_EAGER", self.lc.SITECUSTOMIZE)
        self.assertNotIn("sglang", self.lc.SITECUSTOMIZE)

    def test_negative_observe_eager_is_resolved_before_the_child(self) -> None:
        args = self.lc.build_parser().parse_args(["--model", "m", "--gpu", "0", "--out", "o", "--framework", "vllm"])
        self.assertEqual(args.observe_eager, -1)
        with mock.patch.object(self.lc, "parent_main", return_value=0) as parent, \
                redirect_stderr(io.StringIO()):
            self.lc.main(["--model", "m", "--gpu", "0", "--out", "o", "--framework", "vllm"])
        self.assertEqual(parent.call_args.args[0].observe_eager, 0)

    def test_stitch_all_records_capture_path_from_the_directory_name(self) -> None:
        from roofsim.frontends.runtime_hook import CALLS_NAME, MANIFEST_NAME

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name in ("pid7", "pid7-eager"):
                d = out / name
                d.mkdir()
                (d / MANIFEST_NAME).write_text(json.dumps({"framework": "fwx", "subgraphs": []}), encoding="utf-8")
                (d / CALLS_NAME).write_text("", encoding="utf-8")
                graph = SimGraph(graph_id="fwx_subgraph_0", source_frontend=SRC)
                spec = FragmentSpec(fragment_id="fwx_subgraph_0", graph=graph, placeholders=[], outputs=[],
                                    node_inputs={}, frame_id=None, num_fx_nodes=0)
                graph.save(d / "fwx_subgraph_0.simgraph.json")
                (d / "fwx_subgraph_0.fragment.json").write_text(json.dumps(spec.to_dict()), encoding="utf-8")
            reports = self.lc.stitch_all(out, "m")
            self.assertEqual(sorted(reports), ["pid7", "pid7-eager"])
            self.assertEqual(reports["pid7"]["capture_path"], "runtime_compile")
            self.assertEqual(reports["pid7-eager"]["capture_path"], "eager_observer")
            (out / "pid9").mkdir()  # a directory without fragments is skipped
            self.assertEqual(sorted(self.lc.stitch_all(out, "m")), ["pid7", "pid7-eager"])


if __name__ == "__main__":
    unittest.main()
