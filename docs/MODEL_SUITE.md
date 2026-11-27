# Production Model Suite (M4-01, Issue #34)

Regression coverage for real production model families **as implemented in
SGLang** (and, import-gated, vLLM). Each model is built from a reduced
HuggingFace `config.json` on the **meta device** (no weights, zero GPU),
captured offline with `roofsim.frontends.fx_capture.capture_fx` for one
prefill and one decode step, then lowered and simulated.

| Item | Location |
| :--- | :--- |
| Manifests (families, reduced configs, expected traits, allow-lists) | `configs/model_suite/sglang.json`, `configs/model_suite/vllm.json` |
| SGLang capture harness (test-only, all SGLang-specific code) | `tests/model_suite/sglang_harness.py` |
| vLLM capture harness (import-gated, **never run**) | `tests/model_suite/vllm_harness.py` |
| Subprocess entry point | `tests/model_suite/run_capture.py` |
| Torch-free assertions | `tests/model_suite/checks.py`, `tests/model_suite/simulation.py` |
| Suites | `tests/model_suite/test_sglang_model_suite.py`, `tests/model_suite/test_vllm_model_suite.py` |
| Generic frontend unit tests | `tests/test_frontend_module_scopes.py` (torch-free), `tests/test_frontend_runtime_patterns.py` (torch) |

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

### Capture report (reduced configs)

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

### Indicative step times (reduced configs, colocated TP=1, preset `none`)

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
  * `layernorm.{RMSNorm, GemmaRMSNorm, Gemma3RMSNorm, Gemma4RMSNorm, RMSNormWithoutScale, LayerNorm}` -> `norm` (prologue `elementwise`)
  * `activation.{SiluAndMul, GeluAndMul, SituAndMul, NewGELU, QuickGELU, ReLU2, XIELU}` -> `activation`
  * rotary classes in `rotary_embedding.{base, rope_variant, yarn, mrope}` -> `elementwise` (`rope`)
  * `moe.topk.TopK` -> `moe_router` (`top_k`, `n_routed_experts`)
  * `moe.fused_moe_triton.layer.FusedMoE` -> `moe_fused` (`n_experts`, `top_k`, routed-only `flops`)
  * `logits_processor.LogitsProcessor` -> `lm_head` (`flops` over projected rows)
* `roofsim` (new built-in set): `roofsim_capture::attention` -> `attention` (heads, head dims, kind, window; MLA latent width).

## Not supported yet

| Family / feature | Reason |
| :--- | :--- |
| Qwen2-VL / Qwen2.5-VL vision tower | The vision rotary cache grows from `grid_thw` *values* at runtime, and the window index uses `unique_consecutive` / `Tensor.item()`. Not traceable on meta tensors without model-specific code. |
| LLaVA (`LlavaForConditionalGeneration`) | SGLang builds the CLIP tower through its generic HF-transformers backend, which fails to construct (`'Conv2d' object has no attribute 'num_embeddings'`). |
| DeepSeek on SGLang's CPU path without yarn rope scaling | SGLang's CPU `get_rope_cpu` only accepts `deepseek_yarn`. Real V2/V3 checkpoints carry yarn, so the reduced config keeps it. |
| Shared-expert fusion (DeepSeek, `num_fused_shared_experts > 0`) | Not exercised: SGLang disables it on the CPU path, so the shared expert is a separate dense MLP in the captured graph. |
| Quantized checkpoints (FP8 / FP4 / AWQ / GPTQ) | Not attempted: all reduced configs are bf16. Quantized linear methods call CUDA-only kernels. |
| **vLLM (Phase B)** | **Not installed** in the local test environment (`roofsim-dev`, see README "Local test environment"). The manifest (`configs/model_suite/vllm.json`, `"verified": false`) and an import-gated harness exist, but the harness has **never run**. An isolated environment is needed (Agent A decision). |
| Online hook (`make_roofsim_compile_backend` in a live SGLang server) | **Not attempted.** It needs a servable model with real weights; downloading weights is out of scope for this issue. |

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
