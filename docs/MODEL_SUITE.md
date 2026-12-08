# Production Model Suite (M4-01, Issues #34, #58)

Regression coverage for real production model families **as implemented in
SGLang and in vLLM**. Each model is built from a reduced
HuggingFace `config.json` on the **meta device** (no weights, zero GPU),
captured offline with `roofsim.frontends.fx_capture.capture_fx` for one
prefill and one decode step, then lowered and simulated.

| Item | Location |
| :--- | :--- |
| Manifests (families, reduced configs, expected traits, allow-lists) | `configs/model_suite/sglang.json`, `configs/model_suite/vllm.json` |
| SGLang capture harness (test-only, all SGLang-specific code) | `tests/model_suite/sglang_harness.py` |
| vLLM capture harness (test-only, all vLLM-specific code) | `tests/model_suite/vllm_harness.py` |
| Subprocess entry point | `tests/model_suite/run_capture.py` |
| Torch-free assertions | `tests/model_suite/checks.py`, `tests/model_suite/simulation.py` |
| Cross-framework comparison + committed SGLang reference summary | `tests/model_suite/cross_framework.py`, `tests/model_suite/sglang_reference_summary.json` |
| Suites | `tests/model_suite/test_sglang_model_suite.py`, `tests/model_suite/test_vllm_model_suite.py` |
| Generic frontend unit tests | `tests/test_frontend_module_scopes.py`, `tests/test_frontend_vllm_rules.py` (torch-free), `tests/test_frontend_runtime_patterns.py` (torch) |

## Running

```bash
# <python> = an interpreter with torch + sglang, e.g. the dedicated roofsim-dev env
# (README "Local test environment"; agents: runtime.python_bin in configs/agents/agents.local.json)
# ~70 s, one subprocess per family, in parallel
<python> -m pytest -o addopts="" tests/model_suite -v
# coverage JSON used for the tables below
ROOFSIM_SGLANG_SUITE_REPORT=/tmp/sglang_coverage.json <python> -m pytest tests/model_suite
# one family by hand (writes <out>/<family>.capture.json with graphs + capture reports)
<python> tests/model_suite/run_capture.py --framework sglang --family deepseek_v3_mla_moe --out /tmp/cap
```

Without torch or sglang (GitHub CI) the suites skip cleanly; the manifest
format, the structural checks and the module-scope machinery are still covered
by torch-free unit tests.

### Running the vLLM suite

vLLM and SGLang cannot share one environment. The vLLM suite runs in the
isolated `roofsim-vllm` environment (Python 3.12, `roofsim` editable with
`.[dev,server,yaml,schema]`, `vllm==0.34.0`, which pulls `torch 2.14.0+cu130`
and `transformers 5.22.2`). It needs no GPU and downloads no weights:

```bash
V=/mnt/cpfs/zbl-cpfs-new/USERS/miyaa/work/envs/roofsim-vllm/bin/python   # host-specific path
# ~55 s, one subprocess per family, in parallel
CUDA_VISIBLE_DEVICES="" $V -m pytest -o addopts="" tests/model_suite/test_vllm_model_suite.py -v
ROOFSIM_VLLM_SUITE_REPORT=/tmp/vllm_coverage.json CUDA_VISIBLE_DEVICES="" $V -m pytest tests/model_suite/test_vllm_model_suite.py
CUDA_VISIBLE_DEVICES="" $V tests/model_suite/run_capture.py --framework vllm --family deepseek_v3_mla_moe --out /tmp/cap
```

In `roofsim-dev` (no vllm) and on GitHub CI, every vLLM test skips with the
reason `torch + vllm not installed`.

### How a model is captured (SGLang)

1. A single-rank gloo process group is created and `ServerArgs(device="cpu")`
   is published. `CUDA_VISIBLE_DEVICES=""` and `SGLANG_USE_CPU_ENGINE=1`
   select SGLang's CPU code paths.
2. The model is built through SGLang's own loader
   (`ModelConfig` + `_initialize_model`) under `torch.device("meta")`, then
   `post_load_weights()` runs, as SGLang's dummy loader does. Every
   `BaseFusedOp` is switched to its compile-safe pure-PyTorch path
   (`enter_torch_compile`).
3. The stateful attention backend is replaced by `CaptureAttentionBackend`,
   which emits `roofsim_capture::attention` (`src/roofsim/frontends/capture_ops.py`).
   That op declares the KV cache as `[B, S_ctx, kv_heads*head_dim]` tensors
   whose sizes come from a `kv_context` model input, so `S_ctx` is symbolic.
   For MLA models the cache is the latent `[B, S_ctx, kv_lora_rank + rope]`
   in both phases.
4. `capture_fx(trace_mode="export")` uses dynamic `B`, `S_new`, `S_ctx`. The
   step returns the logits of the last position per sequence.

### How a model is captured (vLLM)

1. `VLLM_TARGET_DEVICE=cpu` and `CUDA_VISIBLE_DEVICES=""` select vLLM's CPU
   platform. A single-rank gloo group and the model-parallel groups are
   created inside `set_current_vllm_config` (the first-run failure in #58 was
   `initialize_model_parallel` called outside that context).
2. The model is built through vLLM's own loader, `initialize_model(vllm_config)`,
   under `torch.device("meta")` with bf16 as the default dtype. The config is
   `ModelConfig(dtype="bfloat16", enforce_eager=True)` with
   `LoadConfig(load_format="dummy")`. `CompilationConfig(custom_ops=["none"])`
   puts every `CustomOp` on its pure-PyTorch `forward_native`. MLA models get
   the reference `CPU_MLA` backend, because `AMX_MLA` would pack weights with
   native CPU kernels that the CUDA wheel does not ship. For each
   `MLAAttention`, `process_weights_after_loading()` derives the absorbed
   `W_UK_T` / `W_UV` from `kv_b_proj`, as vLLM's loader does.
3. The kernels that cannot run offline are replaced at vLLM's own kernel
   boundary by `roofsim_capture` stubs:
   * `Attention.forward` -> `roofsim_capture::attention` with a
     `[B, S_ctx, kv_heads*head_dim]` K and V cache.
   * `MLAAttention.forward` keeps vLLM's MLA math. Prefill decompresses
     through `kv_b_proj` and runs `mha`. Decode runs the absorbed path:
     `_prepare_mqa_query` (BMM with `W_UK_T`), the `mla` kernel stub, then
     `_v_up_proj` (BMM with `W_UV`). The cache is the latent
     `[B, S_ctx, kv_lora_rank + rope]` in both phases.
   * MoE: `router.select_experts` -> `roofsim_capture::moe_router`, and
     `routed_experts.forward_modular` -> `roofsim_capture::moe_experts` over
     the stacked `w13` / `w2` weights. The gate GEMM, shared experts,
     routed scaling and the final reduction stay vLLM code.
   * The CPU GEMM dispatcher `layer.cpu_linear` is set to
     `torch.nn.functional.linear`, which is vLLM's own CPU fallback.
4. During capture, `vllm.ir.enable_torch_wrap(False)` makes vLLM IR ops
   (`rms_norm`, `fused_add_rms_norm`) dispatch to their native implementation,
   as vLLM does without Inductor, so module scopes can peel the fused residual
   add. `tensor.data` reads become a traced `detach()`, because vLLM layers
   pass `self.weight.data` to kernels and `torch.export` would otherwise lift
   the weight as an untraceable fake constant.
5. VLMs (Gemma3): the vision tower + projector run on `pixel_values`, and the
   image tokens are prepended to the prompt embeddings in prefill, as in the
   SGLang harness.

## Coverage (SGLang 0.5.22, torch 2.14.1, transformers 5.19.0)

All six families capture, lower and simulate. **Unmapped ops: 0 everywhere**,
so the allow-lists are empty.

| Family | Structure | SGLang class | Captured | Lowered (4 presets x 4 strategies x 2 chips) | Simulated (prefill + decode, B300 + H200) | Unmapped ops |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `llama_dense_gqa` | dense GQA | `LlamaForCausalLM` | yes | 32/32 per phase | yes | 0 |
| `qwen2_dense_gqa_tied` | dense GQA, tied embeddings, QKV bias | `Qwen2ForCausalLM` | yes | 32/32 | yes | 0 |
| `mixtral_sparse_moe` | sparse MoE (top-2 of 8) | `MixtralForCausalLM` | yes | 32/32 | yes | 0 |
| `qwen3_moe_sparse_moe` | sparse MoE, q/k-norm | `Qwen3MoeForCausalLM` | yes | 32/32 | yes | 0 |
| `deepseek_v3_mla_moe` | MLA + MoE (dense prefix layer, shared expert, grouped routing) | `DeepseekV3ForCausalLM` | yes | 32/32 | yes | 0 |
| `gemma3_vlm` | VLM: SigLIP tower + projector + Gemma3 decoder | `Gemma3ForConditionalGeneration` | yes | 32/32 | yes | 0 |

Presets: `none`, `vllm_default`, `deepep_unfused`, `sglang_megamoe`.
Strategies: colocated TP=1, TP=8, EP=8, P-D (TP=2/EP=2 per role). These reuse
the #33 invariant-matrix builders.

## Coverage (vLLM 0.34.0, torch 2.14.0+cu130, transformers 5.22.2)

Run in `roofsim-vllm` on 2026-11-27. All six families capture, lower and
simulate, and pass every assertion listed below. **Unmapped ops: 0
everywhere**, so the allow-lists are empty. The manifest is
`configs/model_suite/vllm.json` (`"verified": true`).

| Family | Structure | vLLM class | Captured | Lowered (4 presets x 4 strategies x 2 chips) | Simulated (prefill + decode, B300 + H200) | Unmapped ops |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `llama_dense_gqa` | dense GQA | `LlamaForCausalLM` | yes | 32/32 per phase | yes | 0 |
| `qwen2_dense_gqa_tied` | dense GQA, tied embeddings, QKV bias | `Qwen2ForCausalLM` | yes | 32/32 | yes | 0 |
| `mixtral_sparse_moe` | sparse MoE (top-2 of 8) | `MixtralForCausalLM` | yes | 32/32 | yes | 0 |
| `qwen3_moe_sparse_moe` | sparse MoE, q/k-norm | `Qwen3MoeForCausalLM` | yes | 32/32 | yes | 0 |
| `deepseek_v3_mla_moe` | MLA + MoE (dense prefix layer, shared expert, grouped routing) | `DeepseekV3ForCausalLM` | yes | 32/32 | yes | 0 |
| `gemma3_vlm` | VLM: SigLIP tower + projector + Gemma3 decoder | `Gemma3ForConditionalGeneration` | yes | 32/32 | yes | 0 |

### vLLM capture report (reduced configs)

| Family | Phase | FX | Sim | Fold | Op histogram (layer groups expanded) |
| :--- | :--- | ---: | ---: | :--- | :--- |
| llama_dense_gqa | prefill / decode | 377 | 15 | 3x | attention 3, gemm 12, norm 7, elementwise 10, activation 3, embedding 1, lm_head 1 |
| qwen2_dense_gqa_tied | prefill / decode | 380 | 15 | 3x | same as Llama (lm_head reads the tied embedding) |
| mixtral_sparse_moe | prefill / decode | 389 | 15 | 3x | attention 3, gemm 9, moe_router 3, moe_fused 3, norm 7, elementwise 10, embedding 1, lm_head 1 |
| qwen3_moe_sparse_moe | prefill / decode | 485 | 17 | 3x | as Mixtral + 6 q/k norms (norm 13) |
| deepseek_v3_mla_moe | prefill | 685 | 43 | 3x (MoE layers; dense layer 0 unfolded) | attention 4 (`mha`), gemm 27, moe 3+3, norm 17, activation 4, elementwise 27, embedding 1, lm_head 1 |
| deepseek_v3_mla_moe | decode | 717 | 47 | 3x | attention 4 (`mla`, absorbed), gemm 31 (incl. `W_UK_T`/`W_UV` BMMs), moe 3+3, norm 17, elementwise 31, ... |
| gemma3_vlm | prefill | 905 | 59 | 2x vision block + 2x (sliding+full) decoder pair | attention 6 (2 vision `mha` via `vllm::torch_sdpa_wrapper` + 4 decoder `gqa`), gemm 26, norm 31, elementwise 27, activation 6, embedding 2, lm_head 1 |
| gemma3_vlm | decode | 814 | 35 | 2x decoder pair | attention 4, gemm 16, norm 25, elementwise 14, activation 4, embedding 1, lm_head 1 |

Collapsed module scopes: `*RMSNorm` / `LayerNorm`, `SiluAndMul` /
`GeluAndMul`, `*RotaryEmbedding` and `LogitsProcessor`. *Constants*: the
rotary `cos_sin_cache`. MLA: vLLM registers `W_UK_T` / `W_UV` as
**parameters** next to `kv_b_proj`. Prefill reports `W_UK_T` + `W_UV` as
unread, decode reports `kv_b_proj.weight` as unread (262144 B each), and the
weight-byte check accounts for both.

### Cross-framework consistency (vLLM vs SGLang, same reduced configs)

`test_cross_framework_consistency` compares each vLLM capture with the
committed SGLang reference summary (`tests/model_suite/sglang_reference_summary.json`,
produced in `roofsim-dev` by `run_capture.py` + `cross_framework.py summarize`).
The SGLang suite asserts that this reference is current. Compared per phase:
weight bytes read per step; counts of `attention`, GEMMs with weights,
`moe_router`, `moe_fused`, `lm_head`, `norm` and `embedding`, both in total
and inside one folded block; and the folded `repeat`s.
Reproduce by hand with
`cross_framework.py compare --a tests/model_suite/sglang_reference_summary.json --b <vllm capture dir>`.

| Family | Weight bytes / step | attention / gemm_w / moe / lm_head / norm | Folded `repeat` | Result |
| :--- | :--- | :--- | :--- | :--- |
| llama_dense_gqa | 4,394,496 both | 3 / 12 / 0+0 / 1 / 7 both | 3 | identical |
| qwen2_dense_gqa_tied | 3,872,512 both | 3 / 12 / 0+0 / 1 / 7 both | 3 | identical |
| mixtral_sparse_moe | 11,484,672 both | 3 / 9 / 3+3 / 1 / 7 both | 3 | identical |
| qwen3_moe_sparse_moe | 6,766,464 both | 3 / 9 / 3+3 / 1 / 13 both | 3 | identical |
| deepseek_v3_mla_moe | 8,603,488 both (both phases) | prefill 4 / 27 / 3+3 / 1 / 17, decode 4 / 31 / 3+3 / 1 / 17 both | 3 | identical; parameter bytes differ (below) |
| gemma3_vlm | prefill 5,753,344, decode 4,989,952 both | prefill 6 / 26 / 0 / 1 / 31, decode 4 / 16 / 0 / 1 / 25 both | prefill 2, 2; decode 2 | identical |

Both runtimes fuse QKV (`qkv_proj`) and gate/up (`gate_up_proj`), so the GEMM
counts match one for one. The explained differences:

* **Registered parameter bytes, DeepSeek MLA** (vLLM 8,865,632 vs SGLang
  8,603,488, +262,144 B). vLLM keeps the absorbed `W_UK_T` / `W_UV` as
  registered parameters next to `kv_b_proj`. SGLang's `w_kc` / `w_vc` are
  plain tensors (*derived weights* in the capture report). The bytes read per
  step are identical in both phases. This is reported as a note
  (`param_notes`), not as a structural difference.
* **Weightless elementwise ops** are not compared, because they follow each
  runtime's kernel decomposition:
  * Gemma3: SGLang's Gemma3 rotary embedding computes cos/sin per step
    (`inv_freq` matmul, `cos`/`sin`, rotate-half `neg`/`cat`, casts) outside
    any registered layer class. So it stays op-level: 111 / 97 elementwise
    plus 2 weightless `matmul` GEMMs. vLLM uses its generic `RotaryEmbedding`
    with a cached `cos_sin_cache`, collapsed into one `rope` op per attention
    (27 / 14).
  * DeepSeek prefill: SGLang assembles K with in-place `copy_` into
    preallocated buffers (20 `copy_`). vLLM uses `cat` (39 vs 27 elementwise).
  * DeepSeek decode: vLLM concatenates the absorbed query and the latent key
    for the MQA kernel (`[ql_nope, q_pe]`, `[kv_c, k_pe]`), which adds 4
    elementwise ops (31 vs 27).
  * The SigLIP patch embedding is a `conv2d` in SGLang and a `linear` over
    unfolded patches in vLLM. Both are one GEMM with the same weight bytes.

### SGLang capture report (reduced configs)

`FX` = FX nodes traced, `Sim` = SimGraph nodes after collapsing and folding,
`Fold` = layer groups found, as `repeat x`.

| Family | Phase | FX | Sim | Fold | Op histogram (layer groups expanded) |
| :--- | :--- | ---: | ---: | :--- | :--- |
| llama_dense_gqa | prefill / decode | 351 | 15 | 3x | attention 3, gemm 12, norm 7, elementwise 10, activation 3, embedding 1, lm_head 1 |
| qwen2_dense_gqa_tied | prefill / decode | 354 | 15 | 3x | same as Llama (lm_head reads the tied embedding as an input) |
| mixtral_sparse_moe | prefill / decode | 420 | 15 | 3x | attention 3, gemm 9, moe_router 3, moe_fused 3, norm 7, elementwise 10, embedding 1, lm_head 1 |
| qwen3_moe_sparse_moe | prefill / decode | 498 | 17 | 3x | as Mixtral + 6 q/k norms (norm 13) |
| deepseek_v3_mla_moe | prefill | 782 | 49 | 3x (MoE layers; dense layer 0 stays unfolded) | attention 4 (`mha`), gemm 27, moe_router 3, moe_fused 3, norm 17, activation 4, elementwise 39, embedding 1, lm_head 1 |
| deepseek_v3_mla_moe | decode | 734 | 45 | 3x | attention 4 (`mla`, absorbed), gemm 31 (incl. `w_kc`/`w_vc` BMMs), moe 3+3, norm 17, elementwise 27, ... |
| gemma3_vlm | prefill | 779 | 115 | 2x vision block + 2x (sliding+full) decoder pair | attention 6 (2 vision `mha` via SDPA + 4 decoder `gqa`), gemm 28 (incl. conv patch-embed), norm 31, elementwise 111, activation 6, embedding 2, lm_head 1 |
| gemma3_vlm | decode | 642 | 90 | 2x decoder pair | attention 4, gemm 18, norm 25, elementwise 97, activation 4, embedding 1, lm_head 1 |

Module scopes collapsed per model include `RMSNorm` / `Gemma3RMSNorm`,
`SiluAndMul` / `GeluAndMul` / `QuickGELU`, the rotary embedding classes,
`TopK`, `FusedMoE` and `LogitsProcessor`. *Constants* (derived tables
attached to no node) are the rotary caches / `inv_freq` and SigLIP
`position_ids`. *Derived weights*: DeepSeek decode reads `w_kc`/`w_vc`
(re-laid-out from `kv_b_proj` by `post_load_weights`). `kv_b_proj.weight` is
reported unread in decode, and the weight-byte check accounts for both.

### Assertions per family and phase

* `validate() == []` and `.simgraph.json` round-trip, for folded and unfolded graphs; symbolic dims are exactly `B, S_new, S_ctx`.
* Unmapped ops: none, unless allow-listed with a written reason.
* Primitives: decoder attention kind and heads (`gqa` 8/2; DeepSeek `mha` in prefill, `mla` in decode), each declaring a `[B, S_ctx, ...]` KV cache; exactly one `lm_head` (tied for Qwen2 / Gemma3); MoE `moe_router` -> `moe_fused` edge with `top_k == 2`, `n_experts == 8`; dense models have no MoE ops; the VLM has 2 vision attention layers in prefill and 0 in decode.
* Folding: the largest group's `repeat` equals the repeated decoder layers (divided by the layer period, which is 2 for Gemma3's sliding/full pair). The folded op multiset times `repeat` equals the unfolded multiset, and so does `expand_layer_groups()`.
* Weights: folded == unfolded weight bytes, and weight bytes == parameter bytes - unread + derived.
* Lowering + `simulate_step` succeed in all 32 cells per phase. TP inserts exactly two TP all-reduces per layer (attention + MLP/MoE; #43); EP inserts all-to-all dispatch/combine for MoE models; P-D prefill bills a positive `kv_transfer`. The KV footprint is positive, and decode step time and KV footprint grow with `S_ctx`.

### Scaling check

`llama_dense_gqa` is captured with a reduced config (3 layers, hidden 1024,
8/2 heads x 128) and a **full Llama-3-8B-size** config (32 layers, hidden
4096, 32/8 heads x 128, vocab 128256). Both run on meta, so no parameter
memory is allocated. The suite asserts the two graphs are identical up to
tensor sizes and `repeat`: same node sequence (op type, tensor ranks, group
membership, attention kind), same edge topology, same symbolic dims, and
decoder `repeat` 3 vs 32.

Note: the reduced config must keep the **head ratio class**. With 4 q / 1 kv
heads the reduced model is `mqa` while 32/8 is `gqa`, a real structural
difference that the check catches.

### Indicative step times (SGLang captures, reduced configs, colocated TP=1, preset `none`)

These graphs are tiny (hidden 256), so absolute numbers only show that the
whole pipeline runs. Do not read them as model performance.

| Family | Prefill B300 / H200 (us), B=1, S=1024 | Decode B300 / H200 (us), B=8, ctx=1024 |
| :--- | :--- | :--- |
| llama_dense_gqa | 8.9 / 16.0 (hbm) | 1.4 / 2.3 (hbm) |
| qwen2_dense_gqa_tied | 8.9 / 16.0 | 1.4 / 2.3 |
| mixtral_sparse_moe | 7.7 / 13.9 | 2.3 / 3.8 |
| qwen3_moe_sparse_moe | 7.6 / 13.7 | 1.7 / 2.8 |
| deepseek_v3_mla_moe | 15.5 / 28.1 | 1.8 / 3.1 |
| gemma3_vlm | 22.7 / 39.0 | 1.9 / 3.2 |

**VLM caveat (#37):** ungrouped nodes cannot be phase-gated. In this capture
the vision tower is only traced in the prefill graph, so the decode graph has
no vision nodes and decode numbers are unaffected. If one graph were used for
both phases, the ungrouped projector / patch-embed nodes would be billed on
every decode step until #37 lands.

## Generic frontend changes made for real models

No model names appear in `src/`. Each item has unit tests (torch-free where
possible).

1. **Module-scope collapsing** (`src/roofsim/frontends/module_scopes.py`, `fx_capture._Converter`).
   Registry rules named `module::<python.module>.<Class>` collapse every call
   of a matching layer into one canonical node, using
   `node.meta["nn_module_stack"]`. Calls that would create a cycle are
   rejected with a warning and fall back to op-level mapping. Optional
   `prologue_op` peels the residual add off fused add+norm layers, so the TP
   pass still sees the residual join and folding sees identical layers.
   Disable with `capture_fx(..., collapse_modules=False)`.
2. **Transparent HOP inlining**: `wrap_with_autocast`,
   `wrap_with_set_grad_enabled` and `wrap` are inlined, including nested
   bodies with dotted sub-module paths.
3. **Weight classification**: tensors aliasing the same storage view share
   one key (shared rotary caches). Non-persistent buffers are *constants*
   attached to no node. Views of a read parameter are tied inputs. Load-time
   re-laid-out tensors are *derived weights*. Parameters never read,
   including ones a trace never touches, are reported as `unread_weights`.
4. **In-place `out=` / `op_` writes** propagate the data dependency to later
   readers of the written buffer (schema `alias_info.is_write`). Example:
   DeepSeek's `torch.bmm(..., out=buf)` before `o_proj`.
5. **Pass-through members** of a collapsed scope (e.g. `flatten(positions)`
   inside a rotary layer) keep their external origin, so later layers do not
   depend on layer 0's rotary node.
6. **Integer-only nodes** (index casts, position arithmetic) get `flops = 0`,
   since `compute_dtype "none"` has no chip capability.
7. **Collapsed-node input order**: activations first, then tied weights, then
   integer tensors, because cost rules read `inputs[0]` / `inputs[1]`.

### Registry rules added

* `aten`: `conv1d/2d/3d`, `convolution`, `conv_transpose*` -> `gemm` with implicit-GEMM `flops`; `bitwise_not/xor`, `logical_xor`, rounding, `isnan/isinf`, `outer`, avg/max/adaptive pooling, `pixel_(un)shuffle`, `prod/all/any/argmax/argmin/logsumexp` -> `elementwise`. Skipped (no data / layout only): `numpy_T`, `mT`, `mH`, `adjoint`, `randint`, `rand*`, `randperm`, `empty_strided`, `lift`, `resolve_conj/neg`, `*_copy` view variants, `_reshape_alias`, `unfold`. `scaled_dot_product_attention` now records `kv_len` (keys per query) and declares no persistent KV cache.
* `sglang` module rules (`sglang.srt.layers.*`, generic layer classes only):
  * `layernorm.*RMSNorm` (glob: any class name ending in `RMSNorm`), `layernorm.RMSNormWithoutScale`, `layernorm.LayerNorm` -> `norm` (prologue `elementwise`)
  * `activation.{SiluAndMul, GeluAndMul, SituAndMul, NewGELU, QuickGELU, ReLU2, XIELU}` -> `activation`
  * `rotary_embedding.*RotaryEmbedding` (glob: any rotary class in any submodule) -> `elementwise` (`rope`)
  * `moe.topk.TopK` -> `moe_router` (`top_k`, `n_routed_experts`)
  * `moe.fused_moe_triton.layer.FusedMoE` -> `moe_fused` (`n_experts`, `top_k`, routed-only `flops`)
  * `logits_processor.LogitsProcessor` -> `lm_head` (`flops` over projected rows)
* `roofsim` (new built-in set): `roofsim_capture::attention` -> `attention` (heads, head dims, kind, window; MLA latent width).

### Generic changes for vLLM (Issue #58)

No model-family or attention-backend names appear in `src/` rule patterns:
variant layer classes (e.g. a model-specific RMSNorm or rotary variant) are
matched by class-name suffix globs, and a test rejects family names anywhere in
a rule pattern, class name included. Model-specific activations whose class
name carries a family / vendor name (vLLM `SwigluOAIAndMul`) are deliberately
not mapped; a model using one fails the 0-unmapped-ops check instead of
silently passing. Since #57 every rule is data: the JSON rule packs
`configs/op_rules/{aten,vllm,sglang,roofsim}.json` (one per framework, plus the
neutral `aten` pack and the `roofsim` capture-stub pack), loaded by name by
`default_registry(packs=[...])`; attribute extractors are referenced by neutral
names from `roofsim.frontends.attribute_extractors`.

1. **`vllm` module rules** (`vllm.model_executor.layers.*`, generic layer
   classes only):
   * `layernorm.*RMSNorm` (glob) and `layernorm.LayerNorm` -> `norm` (prologue `elementwise`)
   * `activation.{SiluAndMul, MulAndSilu, GeluAndMul, SituAndMul, FatreluAndMul, GELU, GELUTanh, NewGELU, FastGELU, QuickGELU, ReLUSquaredActivation, XIELU}` -> `activation`
   * `rotary_embedding.*RotaryEmbedding` (glob) -> `elementwise` (`rope`)
   * `logits_processor.LogitsProcessor` -> `lm_head`
2. **vLLM ViT attention wrappers**: one glob `vllm::*_wrapper` (vLLM 0.34.0
   registers one `<backend>_wrapper` op per ViT attention backend, e.g.
   `torch_sdpa_wrapper`) -> `attention`. A new extractor (`_bshd_attention_attrs`) reads the
   token-major `[batch, seq, heads, head_dim]` layout: heads, head dim, kind,
   `kv_len` and no persistent KV cache. Before this, the glob
   `vllm::*attention*` did not match these names, so they were unmapped.
3. **MoE capture stubs** in `capture_ops`: `roofsim_capture::moe_router`
   `(router_logits, correction_bias?, top_k) -> (topk_weights, topk_ids)` and
   `roofsim_capture::moe_experts` `(hidden, topk_weights, topk_ids, w13, w2, w13_bias?, w2_bias?)`.
   They map to `moe_router` / `moe_fused` through the existing
   `_router_attrs` / `_experts_attrs` extractors. They let any runtime whose
   routing / expert kernels sit behind a non-module API declare
   `top_k`, `n_experts`, routed-only FLOPs and the expert weights.
4. **Layer folding alignment** (`layer_folding.py`). Among verified
   candidates with the same period and repeat, the alignment carrying the
   fewest values between copies wins, then the earliest start. Before this,
   the earliest start always won. In vLLM's SigLIP the in-place
   position-embedding add before the first layer is structurally equal to a
   residual add, so the ViT block started one op early. The template then
   held the pre-stack add instead of the last layer's residual, and TP
   inserted 11 instead of 12 all-reduces in Gemma3 prefill. SGLang captures
   are unchanged (the committed reference summary is identical before and
   after).

## Not supported yet

### SGLang

| Family / feature | Reason |
| :--- | :--- |
| Qwen2-VL / Qwen2.5-VL vision tower | The vision rotary cache grows from `grid_thw` *values* at runtime, and the window index uses `unique_consecutive` / `Tensor.item()`. Not traceable on meta tensors without model-specific code. |
| LLaVA (`LlavaForConditionalGeneration`) | SGLang builds the CLIP tower through its generic HF-transformers backend, which fails to construct (`'Conv2d' object has no attribute 'num_embeddings'`). |
| DeepSeek on SGLang's CPU path without yarn rope scaling | SGLang's CPU `get_rope_cpu` only accepts `deepseek_yarn`. Real V2/V3 checkpoints carry yarn, so the reduced config keeps it. |
| Shared-expert fusion (DeepSeek, `num_fused_shared_experts > 0`) | Not exercised: SGLang disables it on the CPU path, so the shared expert is a separate dense MLP in the captured graph. |
| Quantized checkpoints (FP8 / FP4 / AWQ / GPTQ) | Not attempted: all reduced configs are bf16. Quantized linear methods call CUDA-only kernels. |
| Online hook (`make_roofsim_compile_backend` in a live SGLang engine) | Covered; see "Online hook" below. SGLang 0.5.22 torch-compiles the decode path itself; prefill is captured live through the eager-forward observer (Issue #73, [docs/LIVE_CAPTURE.md](LIVE_CAPTURE.md)). |

### vLLM 0.34.0

| Family / feature | Reason |
| :--- | :--- |
| Quantized checkpoints (FP8 / FP4 / AWQ / GPTQ) | Not attempted: all reduced configs are bf16. vLLM's quantized linear / MoE methods call native kernels (CUDA, or `_C` CPU kernels that the CUDA wheel does not ship). |
| Monolithic MoE kernels (`quant_method.is_monolithic`) | Not exercised. The harness stubs the modular path (`router.select_experts` + `routed_experts.forward_modular`) and raises `NotImplementedError` for a monolithic quant method rather than capturing it wrongly. Unquantized MoE on the CPU platform is modular. |
| `AMX_MLA` and CUDA MLA backends | The harness forces the reference `CPU_MLA` backend. `AMX_MLA` packs `kv_b_proj` with native CPU kernels at load time, and the CUDA backends need a GPU. The captured MLA math (prefill decompression, decode absorption) is backend-independent. |
| Sparse MLA / indexer (DeepSeek-V3.2 style) | Not in the manifest. The CPU platform rejects sparse MLA (`use_sparse`). |
| Qwen2-VL / Qwen2.5-VL vision tower | Not attempted on vLLM. Same data-dependent `grid_thw` / `cu_seqlens` (`Tensor.tolist()`) issue as on SGLang. |
| Fused shared experts, DP / EP all-to-all kernels | Not exercised: single rank, CPU platform, TP=1, so the DeepSeek shared expert is a separate dense MLP (as on SGLang). Deployment-level collectives are inserted by RoofSim's passes, not captured. |
| Online hook (`make_roofsim_compile_backend` in a live vLLM server) | Covered from the `roofsim-vllm` env (Issue #73): vLLM 0.34.0 traces the whole forward with a dynamic token axis, so prefill and decode arrive in one fragment; see [docs/LIVE_CAPTURE.md](LIVE_CAPTURE.md). Layer folding of that graph is still open (op rules, Issue #57). |

## Online hook (Issues #61, #73)

`make_roofsim_compile_backend` running inside a live SGLang engine, compared
with the offline capture of the same model.

| Item | Location |
| :--- | :--- |
| Runner (one GPU, idle check, fixed prompts, clean shutdown, stitching) | `scripts/live_capture.py` |
| Stitching / folding / symbolic sizes (pure Python) | `src/roofsim/frontends/fragment_stitch.py` |
| Fragment specs + call trace, `stitch_capture()` | `src/roofsim/frontends/runtime_hook.py` |
| Eager-forward observer (uncompiled phases) | `src/roofsim/frontends/runtime_hook.py` |
| Per-forward phase labels, dynamic-shape binding | `src/roofsim/frontends/fragment_stitch.py` |
| Tests | `tests/test_frontend_fragment_stitch.py` (torch-free), `tests/test_frontend_graph_break_stitch.py` (torch, CPU), `tests/test_frontend_prefill_observation.py` (mostly torch-free), `tests/live/test_live_sglang_capture.py` (GPU-gated) |

```bash
# <python> = roofsim-dev (torch 2.14.1 + SGLang 0.5.22); the GPU must have no compute process
<python> scripts/live_capture.py --model /mnt/cpfs/zbl-cpfs-new/Models/Qwen3-1.7B --gpu 0 --out /tmp/live
ROOFSIM_LIVE_GPU=0 <python> -m pytest tests/live -v     # skipped unless ROOFSIM_LIVE_GPU is set
# offline capture of the same config.json (meta device, CPU)
<python> tests/model_suite/run_capture.py --framework sglang --config <model>/config.json --out /tmp/off
```

The runner starts `sgl.Engine(tp_size=1, enable_torch_compile=True,
torch_compile_max_bs=4, mem_fraction_static=0.3)` with
`CUDA_VISIBLE_DEVICES=<gpu>` in its own session, injects the backend into
every `torch.compile` call through a generated `sitecustomize.py`, generates 4
greedy prompts x 8 tokens, shuts down, kills leftovers of that session by PID,
and checks that none of its PIDs is left on the GPU.

### Why the raw capture was fragments

SGLang's decode path compiles `model.forward` once per batch size (1, 2, 4).
Dynamo cannot trace the FlashInfer / TRT-LLM paged-attention call, so it
breaks the graph there: every decoder layer becomes a QKV + rope fragment, a
KV-view fragment, a KV-store fragment (which returns `q` and the paged cache
views), then a *resume* fragment that receives the attention output from
Dynamo's value stack, and o_proj / add+norm / gate-up / down / add+norm
fragments. One compiled size gives 41 fragments, 255 calls per forward. 27
KV-store fragments are recompiled once per layer, because they guard on the
layer's KV buffer.

### How the fragments are stitched

1. The backend still writes one `.simgraph.json` per fragment. It also writes
   `<id>.fragment.json`, which records which placeholders are weights, rotary
   tables, activations or runtime state, which nodes produce each returned
   value, and which nodes read which placeholder. It wraps the compiled
   callable to log the identity (address, shape, stride, dtype, storage) of
   every tensor passed in and out, for the first 20 000 calls, in
   `calls.jsonl`. Replayed CUDA graphs never run the wrapper.
2. `stitch_capture()` splits the call log into forwards (at every call of the
   entry frame) and links each fragment input to the fragment output with the
   same tensor identity. A value restored from the resume stack is only linked
   if the immediately preceding call returned it. Otherwise its address is a
   re-used allocation.
3. **Graph-break boundary.** Outputs no later fragment reads went to the
   untraced code. When a fragment then receives a tensor no fragment produced,
   a boundary node is built from those inputs and outputs. A
   `[tokens, heads, dim]` query plus paged caches, returning
   `[tokens, heads, v_dim]`, becomes a canonical `attention` node, as with the
   offline `roofsim_capture::attention` stub. Head counts come from the shapes,
   KV heads from the in-step key. The KV cache is declared as
   `[B, S_ctx, kv_heads*head_dim]`. Anything else becomes a `custom` node marked
   `unrecovered` and is listed in `stitch_report.json`.
4. The forwards for the compiled sizes are aligned node by node. Every
   dimension or attribute equal to `k * tokens` in all of them becomes `B*S_new`.
   `lm_head` rows are rebound to `B`, since the runtime prunes to the sampled
   positions. Repeated layers are folded into a `LayerGroup`.

Generic converter fixes needed by the live graphs, with no model names:
* kernels that only write their arguments in place (`sglang::fused_inplace_qknorm(q, k)`,
  `buf.copy_(logits)` inside `LogitsProcessor`) now emit nodes whose outputs are
  the written tensors;
* `_buffers[...]` placeholders, such as the rotary `cos_sin_cache`, are constants, as offline;
* registry rules for `sglang::*qknorm*` (norm), `sglang::*gemm_swiglu*` (one fused GEMM),
  `sglang::store_cache` (skipped: KV traffic is billed on the attention node) and
  `aten::long/int/double` (cast).

### Result (Qwen3-1.7B, GPU 0, 2026-11-27)

Generation is correct with the hook in place:
`' Paris. The capital of the United States'`, `' 2, 2 + 1'`, ... Engine up in
58 s; the whole run took 66 s.

| | Before (Agent A smoke test, per-fragment) | After (stitched) |
| :--- | :--- | :--- |
| Graphs | 41 fragments (one size) / 123 (three sizes) | 1 model graph (`model.simgraph.json`) |
| SimNodes | 690 FX nodes in 41 fragments; 31 fragments map to 0 SimNodes, 5 to 1, 5 to 2 | 312 per forward unfolded; 15 folded (11 per layer x 28 + 4 outside) |
| Attention | none visible | 28 `attention` nodes, `gqa` 16 q / 8 kv heads x 128, one per graph break, 0 unrecovered |
| Layers | 27 identical 19-FX-node fragments, not grouped | `LayerGroup` `repeat = 28` (= `num_hidden_layers`) |
| Symbolic dims | none | `B`, `S_new`, `S_ctx`, from compiled sizes 1, 2, 4 |
| Unmapped ops | `aten::long` | none |

### Online vs offline (same `config.json`)

The offline capture uses the model-suite harness (meta device, CPU,
`torch.export`) on the unmodified Qwen3-1.7B config. Both graphs simulate on
B300 for prefill and decode in all 16 preset x strategy cells. TP inserts
2 all-reduces per layer (56) in both.

| Metric | Online (stitched) | Offline | Match / reason |
| :--- | :--- | :--- | :--- |
| Layer repeat | 28 | 28 | yes |
| Weight bytes | 3 441 149 952 | 3 441 149 952 | yes (tied embedding counted once) |
| Symbolic dims | `B, S_new, S_ctx` | `B, S_new, S_ctx` | yes |
| Attention | `gqa` 16 / 8 x 128 | `gqa` 16 / 8 x 128 | yes |
| Per layer: gemm | 4 | 4 | yes; online the gate/up GEMM is `cutedsl_dual_gemm_swiglu` (weight `[12288, 2048]`), offline `aten::linear` |
| Per layer: activation | 0 | 1 | **no**: SwiGLU is fused into the gate/up GEMM kernel online; offline it is a separate `SiluAndMul` |
| Per layer: norm | 3 | 4 | **no**: online one `fused_inplace_qknorm` kernel normalises q and k together; offline `q_norm` and `k_norm` are two `RMSNorm` calls |
| Per layer: elementwise | 3 (rope + 2 residual adds) | 3 | yes |
| Per layer: attention | 1 | 1 | yes |
| Outside layers | embedding, norm, cast, lm_head | same | yes |
| B300 step, TP=1, preset `none` | prefill (B=1, S=1024) 1701.6 us; decode (B=8, ctx=1024) 630.1 us | 1833.7 us; 631.5 us | prefill is 7 % faster online because of the two fusions below: no separate SwiGLU (`[T, 12288]` read / `[T, 6144]` write) and one q/k norm node instead of two. Both are memory-bound nodes. Decode is weight-bound and agrees within 0.3 % |

The two mismatches are real runtime fusions on this GPU (SM100 CuTe-DSL dual
GEMM, fused qk-norm). They are not capture errors. The online graph describes
the kernels SGLang actually launches.

### What is not recovered

* **Prefill is not compiled by SGLang.** With `enable_torch_compile` only the
  decode path (batch sizes <= `torch_compile_max_bs`) goes through
  `torch.compile`. Prefill runs through the breakable CUDA-graph backend, and
  `tc_piecewise` prefill is rejected by this SGLang version
  (`--cuda-graph-backend-prefill=tc_piecewise` is not allowed). The model
  graph comes from decode forwards. It is still a full step graph: QKV, rope,
  attention with KV cache, MLP, lm_head. Its token axis is the symbolic
  `B*S_new`, so the same graph is simulated for prefill. Kernel choices
  specific to prefill (chunked / ragged prefill attention) are not observed.
* **Attention internals.** The attention kernel is untraceable by definition.
  Its node is rebuilt from the boundary's inputs and outputs: heads, head
  dim, KV cache. Kernel-specific parameters (page size, split-k) are not
  recorded. The paged pool views (`[pages, kv_heads, page, dim]`) are replaced
  by the canonical `[B, S_ctx, kv_heads*head_dim]` declaration.
* **Concrete compiled sizes only.** SGLang compiles the decode forward with
  static shapes per batch size, so the symbolic form is inferred from
  (1, 2, 4) by the `k * tokens` rule. A runtime compiling with a single size
  keeps concrete shapes; the report warns `only one compiled size`.
  `S_ctx` never appears in a compiled graph: it comes only from the canonical
  cache declaration.
* **Runtime state** (positions, KV pool, logits buffer, `out_cache_loc`) are
  external inputs (60 per forward), not nodes. The KV-cache write
  (`store_cache`) is skipped, as offline.
* Fragments of other compiled frames (none in this run) are reported under
  `other_structures` rather than merged.

## Known issues found by the suite

* **#43** (fixed): the TP sharding pass used to treat an `elementwise` op
  reading a model input (rotary embedding + int64 `positions`), a KV-buffer
  `copy_`, a rotate-half `cat` or a `type_as` as a residual add, inserting
  spurious TP all-reduces (Llama: 9 instead of 6 for 3 layers; DeepSeek-V3
  prefill: 9 nodes incl. rope / `copy_` branches, while missing the layer-0
  o_proj all-reduce). A residual add now needs a floating, same-shape skip
  stream produced upstream of the branch. The suite asserts exactly two TP
  all-reduces per layer per step (`tp_all_reduce_count`, layer-group repeat
  included; the Gemma3 vision tower adds its 2 layers in prefill).
* **#37**: ungrouped nodes cannot be phase-gated (see the VLM caveat above).
