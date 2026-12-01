# RoofSim System Architecture Specification

> Status: **Baseline v0.1 (Schema-First)**
> Owner: **Agent A (Tech Lead / Orchestrator)**

---

## 1. Design Philosophy & Non-Goals

RoofSim is a **framework-agnostic LLM inference performance simulator** designed to replace fragile, model-hardcoded Roofline spreadsheets with a reproducible, graph-driven, topology-aware software engine.

### Core Principles
1. **Zero Overfitting to Any Single Model, Framework or Recipe**: The core packages (IR, lowering passes, cost model, hardware, DAG scheduler) MUST NOT encode model-, model-family-, framework- (vLLM, SGLang, …), kernel-library- or operator / quantisation-recipe-specific code paths (no hardcoded layer counts, hidden sizes, model or framework names, fusion presets or dequant recipes as constants).
   - That knowledge lives in versioned data under `configs/` (op-rule packs, fusion recipes, quant recipes) or in adapters registered by name; adding a framework or recipe needs no core code change (see `AGENTS.md` §7).
   - Generality is validated by the **Structural Coverage Matrix** (Dense GQA, Sparse MoE, MLA/Compressed Sparse Attention, Multimodal VLM) **and** by running more than one framework (SGLang + vLLM model suites) through the same neutral assertions.
   - Enforced automatically by `tests/test_framework_neutrality.py` (shrink-only allow-list).
2. **Schema-First & Headless Core**: Every artifact—computation graph (`.simgraph.json`), cluster hardware & network topology (`cluster_hardware.json`), deployment & fusion overrides (`deployment.json`, `graph_patch.json`), and workload (`workload.json`)—is represented by versioned JSON Schemas (`schemas/*.schema.json`). Both the CLI/SDK and the Step 2 ComfyUI-style Node-Graph GUI read and edit the **exact same JSON documents**.
3. **Zero-GPU Core Execution**: Core simulation (`roofsim.ir`, `passes`, `hardware`, `cost`, `engine`, `exporters`) uses pure Python with **no hard dependency on PyTorch or GPU drivers**. `torch` is an optional extra used only by the FX capture frontend and online runtime hook.
4. **Two-Phase Separation**:
   - **Phase 1 (L1 Single-Step / Multi-Stream DAG Engine)**: Deterministic physical Roofline ceilings, HBM capacity & OOM verification, topology-aware collective & P→D KV latency, Perfetto timelines, cost/discount economics, and batch parameter sweeps.
   - **Phase 2 (L2 Request-Level DES Extension)**: Clean `StepCostOracle` boundary allowing a Discrete-Event Simulator (Gateway → CPU Tokenizer → Continuous Batching / Chunked Prefill / Radix Cache → P-node → Fabric KV Transfer → D-node) to query L1 without rewriting core IR or cost equations.

---

## 2. Layered Pipeline Architecture

```text
+-------------------------------------------------------------------------------+
|  Layer 0: Model Frontends (Dual-Input + Dual-Capture)                         |
|  [A] Offline torch.fx / torch.export + FakeTensorMode + SymInt                |
|      + Pluggable Op Adapters (aten / vllm / sglang + JSON custom op rules)    |
|  [B] Online vLLM / SGLang torch.compile Backend Hook -> dumps .simgraph.json  |
|  [C] Declarative Python / JSON Spec Builder -> builds SimGraph directly       |
+---------------------------------------+---------------------------------------+
                                        | Canonical SimGraph (.simgraph.json)
                                        v
+-------------------------------------------------------------------------------+
|  Layer 1: Pluggable Graph Passes (`roofsim.passes`)                           |
|  1. Shape Specialization Pass (bind symbolic B, S_new, S_ctx, E_active)       |
|  2. Runtime Fusion Pass (generic elementwise/QKV + Preset Profiles +          |
|     GUI/JSON custom `graph_patch.json` FusionGroups)                          |
|  3. Parallelism & Sharding Pass (TP/DP/EP/PP/CP tensor sharding + automatic   |
|     insertion of Collective & P->D KVTransfer nodes)                          |
+---------------------------------------+---------------------------------------+
                                        | Lowered, Sharded SimGraph
                                        v
+-------------------------------------------------------------------------------+
|  Layer 2: Hardware Topology & Dual-Mode Cost Model                            |
|  - `ClusterTopology` (`nodes[] + links[]`): heterogeneous P/D pools, chip     |
|    native vs. dequantization compute fallback, auto intra- vs. inter-node     |
|    fabric routing (NVLink / PCIe / DDR / IB / RoCE + oversubscription).       |
|  - Per-Op 4-Way Physical Bounds:                                              |
|      T_compute(dtype), T_hbm(w+act+kv), T_comm(alpha + beta), T_launch        |
|  - Optional SM Contention factor (for fused comm-compute megakernels)         |
|  - Mode 1 (Default): Strict Theoretical Roofline (eta = 1.0)                  |
|  - Mode 2 (Optional): Calibrated Prediction via eta(M, N, K) + Gap Breakdown  |
+---------------------------------------+---------------------------------------+
                                        | Annotated Timed DAG
                                        v
+-------------------------------------------------------------------------------+
|  Layer 3: Execution Engines & Exporters                                       |
|  - L1 Multi-Resource DAG Critical Path Scheduler (multi-stream overlap,       |
|    async DDR/KV prefetch, TBO) -> StepResult                                  |
|  - L2 Extension Point: `StepCostOracle` protocol for Phase 2 DES              |
|  - Exporters: CLI Table / JSON / CSV / Perfetto JSON / Excel (.xlsx) / HTML   |
|  - Step 2 Web API (FastAPI) <-> React + React Flow Dual-Canvas Studio GUI     |
+-------------------------------------------------------------------------------+
```

---

## 3. Canonical IR Specification (`SimGraph`)

A `SimGraph` is a directed acyclic graph (DAG) with explicit **Layer-Template Folding** metadata so large models (40–128 layers) remain compact for both analytical evaluation and GUI rendering:

- **`layer_groups`**: Repeated block metadata (e.g., `encoder_layer` with `repeat=20`, `decoder_layer` with `repeat=20`, `vit_block` with `repeat=32`). Nodes reference a `layer_group_id` so the GUI renders a single unfolded template (15–40 nodes) while edits/fusions automatically propagate to all `repeat` layers. **Phase membership** is declared per layer group via `active_in_phases` (`prefill` and/or `decode`); ungrouped nodes are active in every phase, and a `repeat = 1` group may be used purely to gate a block to a phase (e.g. a VLM patch embedding / aligner that runs only at prefill). Node-level phase overrides are intentionally not supported; if ever added, they may only narrow their group's phases, never widen them.
- **`nodes` (`SimNode`)**: Typed canonical primitives (`gemm`, `grouped_gemm`, `attention`, `sparse_indexer`, `moe_router`, `moe_fused`, `norm`, `activation`, `elementwise`, `embedding`, `lm_head`, `collective`, `kv_transfer`, `memory_prefetch`, `fused_supernode`, `custom`):
  - Input/output `TensorMeta` (symbolic or concrete shapes, storage dtype vs. compute dtype, quantization recipe such as `mxfp4_g32`, `fp4_e2m1_g16`, `fp8_e4m3`, `bf16`).
  - `attributes`: Op-specific semantic parameters (e.g., `attention_kind: mha|gqa|mla|swa|sparse`, `kv_share_source_layer`, `top_k`, `n_routed_experts`, `n_shared_experts`, `collective_kind: all_reduce|all_to_all|all_gather|reduce_scatter|p2p`).
  - `execution`: `stream_id`, `fusion_group_id`, `sharding` spec.
  - `ui_layout`: Optional `{x, y, collapsed}` coordinates preserved round-trip for the Step 2 GUI.
- **`edges` (`SimEdge`)**: Data or control dependencies between node ports (`tensor` vs. `control` dependency for multi-stream synchronization).

---

## 4. Dual-Path vLLM / SGLang Frontend Strategy

1. **Offline Capture (`roofsim.frontends.fx_capture`)**:
   - Runs model construction under `torch._subclasses.fake_tensor.FakeTensorMode` with symbolic dimensions (`B`, `S_new`, `S_ctx`) so 100B–600B models trace in seconds with zero GPU memory.
   - Uses `CanonicalOpRegistry` (`roofsim.frontends.op_registry`) to map `aten.*`, `vllm.*`, and `sglang.*` custom ops to canonical `SimNode`s. Unknown custom ops can be mapped via declarative JSON rule files without touching core Python code.
2. **Online Runtime Hook (`roofsim.frontends.runtime_hook`)**:
   - Exposes a lightweight `torch.compile` backend (`roofsim_capture_backend`) that can be injected into live vLLM or SGLang GPU runs (including Piecewise CUDA Graph subgraphs), translating the real post-lowering FX graph(s) through the same `CanonicalOpRegistry` and exporting portable `.simgraph.json` files.
3. **Declarative Spec Builder (`roofsim.frontends.spec_builder`)**:
   - Allows fast architectural exploration (e.g., paper models or hypothetical layer/KV compression ratios) by constructing the exact same `SimGraph` directly in Python or JSON.

---

## 5. Topology-Aware Hardware & Dual-Mode Cost Model

### Hierarchical Cluster Schema (`cluster_hardware.schema.json`)
Modeled natively as a **Graph (`nodes[] + links[]`)** so it maps 1-to-1 to the Step 2 Hardware Topology Canvas:
- **`chip_profiles`**: Per-dtype peak PFLOPS, **precision capability map** (e.g., `fp4: native` on B300 vs. `fp4: dequant_to_fp8` on H200/SM90), HBM capacity & bandwidth, kernel launch overhead (`launch_overhead_us`), optional calibrated efficiency curve `η(M, N, K)`.
- **`node_profiles`**: Chip type, GPUs per node, Host CPU/DDR capacity & bandwidth, PCIe bandwidth, intra-node fabric (`nvlink5` / `nvlink4` / `pcie`, topology type `nvswitch_full` / `ring` / `mesh`), monthly rental / hourly cost.
- **`cluster_nodes[]`** & **`cluster_links[]`**: Concrete compute nodes (supporting **heterogeneous P/D pools**), gateways, L3 KV storage nodes, and directed/bidirectional links (`ib`, `roce`, `nvlink_scaleup`, `ethernet`) with per-link bandwidth, base latency `α`, and oversubscription ratio.

### Per-Operator Physical Bounds
For each lowered `SimNode`:
1. **`T_compute`**: Derived from per-dtype FLOPs divided by chip effective compute for that dtype (automatically applying dequantization fallback compute/bandwidth rules if chip lacks native support, and optional `1 - comm_sm_fraction` under fused comm-compute contention).
2. **`T_hbm`**: `(weight_bytes + activation_read_write_bytes + kv_cache_bytes) / (hbm_bw * η_hbm)`.
3. **`T_comm`**: For collectives or fused comm-compute ops, routes ranks over `ClusterTopology` to split intra-node vs. inter-node traffic and computes `α_hops + collective_factor * payload_bytes / effective_link_bw`.
4. **`T_launch`**: Optional kernel launch / CUDA graph replay floor (`launch_overhead_us`).
5. **Single-Op Roofline**: `max(T_compute, T_hbm, T_comm, T_launch)` (inside a fused supernode, compute, HBM, and comm overlap naturally unless explicitly serialized by the fusion rule).

---

## 6. Step 2 ComfyUI-Style Dual-Canvas GUI Contract

The Step 2 Web Studio (`web/`, React + `@xyflow/react` + FastAPI in `src/roofsim/api/`) strictly follows **Headless-First**:
1. **Canvas 1 — Cluster & Network Topology**: Add/remove machine nodes, gateway/storage nodes, connect NVLink/RoCE/IB links, edit bandwidth/latency/cost, assign Prefill/Decode roles → directly edits `cluster_hardware.json` + `deployment.json`.
2. **Canvas 2 — Compute Graph & Custom Fusion Editor**: Displays `SimGraph` folded by `layer_groups`. Users double-click a layer template, inspect/add/delete/rewire op nodes, lasso-select adjacent nodes to **Fuse / Unfuse** into a custom `fused_supernode` → directly edits `graph_patch.json`. Each node dynamically color-codes its live bottleneck (`compute`, `hbm`, `comm`, `launch`).
3. **Simulation Inspector**: Interactive Roofline scatter plot, per-op stacked latency breakdown, HBM capacity gauge, unit economics / discount table, and 1-click exports (Perfetto Trace, Excel `.xlsx`, HTML report, raw JSON).
