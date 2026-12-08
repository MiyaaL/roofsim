# Live capture: which phases are observed, and how (Issues #61, #73)

`scripts/live_capture.py` runs a real engine on ONE idle GPU with RoofSim's
capture hook injected into `torch.compile`, then stitches every capture into
one `.simgraph.json` per process. This note records **which phases are
captured live, by which path, and what still comes from the offline capture**.

Framework knowledge here is data in the runner (prompt workload, per-framework
engine options and defaults); `roofsim.frontends.runtime_hook` and
`roofsim.frontends.fragment_stitch` stay framework-neutral
(`tests/test_framework_neutrality.py`).

---

## 1. The problem (#61)

A runtime's own compile covers whatever phases it compiles. In SGLang 0.5.22
`--enable-torch-compile` compiles **decode only**: `decode_cuda_graph_runner`
calls `torch.compile(torch.no_grad()(model.forward))` once per static batch
size. The prefill path never reaches Dynamo, so prefill-specific kernels and
fusions never appear in a capture; prefill had to be simulated from the
decode graph with a symbolic token axis.

## 2. Options compared

### SGLang 0.5.22

| Option | Verdict | Why |
| :--- | :--- | :--- |
| Compiled-prefill CUDA-graph backend (`cuda_graph_config[prefill].backend = "tc_piecewise"`) | **Not reachable** | The enum value exists (`model_executor/cuda_graph_config.py::Backend.TC_PIECEWISE`) and model code branches on it, but `ALLOWED_BACKENDS_PER_PHASE[prefill]` and the CLI `choices` list only `full / breakable / disabled`: any request is rejected while parsing server args. |
| Prefill `full` / `breakable` CUDA graph | Captures no Dynamo graph | `breakable` runs the forward eagerly with graph breaks inserted by the scheduler; the body is never handed to a `torch.compile` backend, so the hook sees nothing. `full` replays a captured graph. |
| Another SGLang version / runtime option | Out of scope | The capture must describe the deployment under study; upgrading the engine to get a compile path would change the thing being measured. |
| `torch.export` / FX of the loaded model object | Not viable for this model | The forward calls fused custom ops and paged attention in non-traceable ways; a whole-model export needs a graph-break-free model, which is the same condition that fails in production. |
| **Observe the uncompiled forward through `torch.compile`** | **Chosen** | Framework modification-free: the hook wraps the module's `forward`; after warm-up the next N `model.forward` calls of the *prefill* path go through `torch.compile(dynamic=False)` with the RoofSim backend. Real weights, real kernels resolved after load, one static trace per input shape. |

Cost of the chosen option: prefill CUDA graphs are switched off for the run
(`disable_prefill_cuda_graph=True`) so prefill goes through Python at all, and
each observed shape costs one Dynamo trace + one export (no Inductor since
RoofSim's backend returns the eager callable). The default prefill backend on
CUDA is `breakable`, i.e. the eager forward is what runs inside the graph
replay too, so the observed forward is the deployment's forward — only the
graph replay wrapper is absent.

### vLLM 0.34.0

vLLM traces the whole model forward **once**, with the token axis dynamic
(`CompilationMode.VLLM_COMPILE`: `torch.compile(fullgraph=True,
dynamic=False, backend=VllmBackend)` inside `torch/_dynamo.eval_frame`-level
wrapping; the FX graphs it lowers carry a symbolic token dim). Both phases run
the same compiled callable, so the existing hook already captures **prefill
and decode**. Nothing new was needed; the work here was making the stitcher
understand that graph (see §3) and verifying it.

Cost: the run needs `cudagraph_mode: "NONE"` and
`VLLM_DISABLE_COMPILE_CACHE=1` so every step executes the captured callable
instead of replaying a CUDA graph or hitting a compile cache. Decode becomes
slower; capture is unaffected.

---

## 3. What was added

| Piece | Where |
| :--- | :--- |
| `compiled_module()` — the module behind a `torch.compile` target (module, bound `forward`, `functools.wraps` chain) | `runtime_hook.py` |
| `EagerForwardObserver` / `observe_eager_forward()` — bounded, arm-file-gated observation of uncompiled forwards; idempotent per module; never raises into the host | `runtime_hook.py` |
| Dynamic-shape fragments: `call_symbol_binding()`, `bind_value()` bind Dynamo symbols (`s0`, `s72`, ...) per call from the runtime shapes, so a dynamic compile stitches to a concrete forward | `fragment_stitch.py` |
| `forward_phase()` / `lm_head_rows()` — per-forward `prefill` / `decode` / `unknown` label (rows of the `lm_head` **output** vs token count; decode width when the graph has no `lm_head`) | `fragment_stitch.py` |
| `symbolize_lm_head_rows()` — logits rows and FLOPs are `k * sequences`, not `k * tokens`; `rebind_lm_head_rows(inputs=False)` keeps the token axis on a prefill `lm_head` input | `fragment_stitch.py` |
| Runner: `--observe-eager N` (default per framework), arm file created by the driver after warm-up, per-framework engine env, solo+batched workload, `summary["phases"]` | `scripts/live_capture.py` |

The observer is installed from the generated `sitecustomize.py`, i.e. only by
the capture run — never in normal operation. It is armed by creating
`<out>/observe.arm`, which the driver does **after** the engine is up, so
synthetic warm-up batches are not observed. It ignores calls made while Dynamo
is compiling (the runtime's own compile still inlines the original forward)
and while a CUDA graph is being captured. `--observe-eager 0` turns it off;
that is the default for a framework whose own compile already serves every
phase.

---

## 4. What the capture reports

`summary.json` gains `phases`:

```json
{
  "captured_live": {
    "decode":  {"capture_dirs": ["pid1234"],        "capture_paths": ["runtime_compile"], "token_counts": [1, 2, 4]},
    "prefill": {"capture_dirs": ["pid1234-eager"],  "capture_paths": ["eager_observer"],  "token_counts": [4, 5, 10, 17]}
  },
  "not_captured_live": [],
  "model_graphs": {"pid1234": {"capture_path": "runtime_compile", "phases": ["decode"], "...": "..."}}
}
```

Each stitched report also carries `capture_path`, per-forward `phase`, and
`model_graph_phases` (the phases of the forwards the *model graph* was built
from; other structures are listed in `other_structures` /
`other_structure_phases`).

## 5. Measured result

Qwen3-1.7B, one B300 (GPU 4), prompts of 4 / 10 / 17 tokens generated one at a
time and a batch of 4 (5/5/7/5 prompt tokens), greedy, 8 new tokens.

| Framework | decode live | prefill live | Prefill graph | Notes |
| :--- | :--- | :--- | :--- | :--- |
| SGLang 0.5.22 (`roofsim-dev`) | `runtime_compile`, tokens 1/2/4, 123 fragments, 0 unrecovered boundaries, 28 layers folded | **`eager_observer`**, tokens 4/5/10/17, 191 fragments, 0 unrecovered boundaries, 28 layers folded | attention recovered at every layer (`graph_break::attention`), GQA 16 q / 8 kv / 128 head dim, weights 3.44 GB, symbols `B, S_ctx, S_new` | The live prefill graph contains kernels the decode capture never shows: `sgl_kernel::rmsnorm`, `sgl_kernel::fused_add_rmsnorm`, `sglang::apply_rope_inplace`. Comparing with the offline capture of the same model: layer repeat, weight bytes, symbolic dims and attention match; the prefill graph has 1 residual add per layer where the decode graph and offline capture have 3 (SGLang fuses the residual add into the norms at prefill). |
| vLLM 0.34.0 (`roofsim-vllm`) | `runtime_compile`, tokens 1/2/4 | **`runtime_compile`**, tokens 10/14/16/17 plus the engine's own 1024/2048/16384 warm-up sizes | attention as one traced op (28), 0 unrecovered boundaries | One dynamic-shape fragment covers every size; symbols `B, S_new`. Layer folding does not fire on this graph yet (below). |

No process was left on the GPU (`pids_still_on_gpu: []`), and the idle-GPU
check ran before each attempt.

## 6. What still comes from the offline capture

* **SGLang**: nothing for the model body at these shapes — both phases are
  captured live. Still offline: shapes not exercised by the workload (other
  batch sizes, long context, chunked prefill), speculative/MTP drafts, VLM
  tower capture, quantised checkpoints, and any kernel behind a graph break
  the stitcher cannot classify.
* **vLLM**: both phases are live, but the stitched graph does not fold into
  layer groups yet, so the folded layer template still comes from the offline
  capture. The cause is the converter/rule pack, not the capture: the traced
  attention op (`vllm::unified_attention_with_output`) carries no
  `num_q_heads` / `num_kv_heads` / `head_dim` attributes and has no edge to
  the KV-cache update, so repeated layers are not structurally identical.
  That belongs with the op rules (`frontends/_builtin_rules.py`, Issue #57),
  not with the live capture.

## 7. Running it

```bash
# SGLang (roofsim-dev: torch 2.14.1 + SGLang 0.5.22); GPU must have no compute process
<roofsim-dev>/bin/python scripts/live_capture.py \
    --model /mnt/cpfs/zbl-cpfs-new/Models/Qwen3-1.7B --gpu 4 --out /tmp/live-sglang

# vLLM (roofsim-vllm: torch 2.14.0 + vLLM 0.34.0); observer off by default (own compile covers both phases)
<roofsim-vllm>/bin/python scripts/live_capture.py --framework vllm \
    --model /mnt/cpfs/zbl-cpfs-new/Models/Qwen3-1.7B --gpu 4 --out /tmp/live-vllm
```

`--observe-eager N` overrides how many uncompiled forwards to observe (0
disables it). The script refuses a GPU with compute processes, runs the engine
with `CUDA_VISIBLE_DEVICES`, kills its own session by PID afterwards and
verifies the GPU is clean.
