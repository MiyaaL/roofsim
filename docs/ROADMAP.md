# RoofSim Milestone Roadmap

This roadmap is structured so **Agent A** can directly synchronize initial Issues to GitHub via `scripts/bootstrap_issues.py`.

---

## Milestone M0: Repository Bootstrap & Governance (Current)
- [x] Initialize `roofsim` repository layout, `pyproject.toml`, `.gitignore`.
- [x] Establish 4-Agent GitHub workflow (`AGENTS.md`, `docs/MULTI_AGENT_WORKFLOW.md`, `.github/` templates, CI, `scripts/gh_ops.py`).
- [x] Lock v0.1 JSON Schemas (`simgraph`, `cluster_hardware`, `deployment`, `workload`) and sample configs.
- [x] Pass pure-Python M0 bootstrap smoke tests (`tests/test_repo_bootstrap.py`).

---

## Milestone M1: Core IR, Topology Model & Dual-Mode Roofline DAG Engine
1. **`[M1-01]` Complete Canonical `SimGraph` IR & Validation (`area:ir`)**
   - Round-trip serialization (`.simgraph.json`), symbolic dimension specialization (`B`, `S_new`, `S_ctx`, `E_active`), `layer_groups` folding/unfolding, and graph topological validation.
2. **`[M1-02]` Topology-Aware Hierarchical Hardware & Network Engine (`area:topology`)**
   - Parse `cluster_hardware.json` (`nodes[] + links[]`), chip precision capability fallback (native vs. dequant), heterogeneous P/D role mapping, and rank-aware intra-node vs. inter-node path routing.
3. **`[M1-03]` Pluggable Lowering & Parallelism Pass Pipeline (`area:passes`)**
   - Implement `PassPipeline`, generic elementwise/QKV fusion, configurable engine Preset Profiles (`sglang_megamoe`, `deepep_unfused`, `vllm_default`), JSON `graph_patch.json` custom fusion groups, and automatic TP/DP/EP/PP/CP sharding + Collective / P→D KV transfer insertion.
4. **`[M1-04]` Dual-Mode Physical Cost Model & L1 Multi-Stream DAG Scheduler (`area:cost-model`)**
   - 4-way physical bounds (`T_compute`, `T_hbm`, `T_comm` with $\alpha+\beta$ Ring/Tree/AllToAll, `T_launch`), SM contention factor, HBM capacity & OOM check, optional calibrated $\eta(M,N,K)$ + Gap breakdown, and multi-resource DAG critical path solver.
5. **`[M1-05]` Multi-Format Exporters & CLI Sweep Engine (`area:exporters`)**
   - CLI `roofsim simulate` & `roofsim sweep`, terminal summary, CSV/JSON, **Perfetto Trace JSON**, **Excel (`.xlsx`)**, and standalone interactive **HTML Report**.

---

## Milestone M2: Dual FX Frontend + Structural Coverage Matrix (vLLM / SGLang Generality)
1. **`[M2-01]` Canonical Op Registry & Pluggable Framework Adapters (`area:fx-frontend`)**
   - Op mapping tables & Fake/Meta stubs for `aten`, `vLLM` (`vllm::*`), `SGLang` (`sglang::*` / `deep_gemm::*`), plus JSON-defined custom op cost rules.
2. **`[M2-02]` Offline `FakeTensor + torch.fx / torch.export` Capture Frontend (`area:fx-frontend`)**
   - Zero-GPU capture with symbolic shapes into `.simgraph.json`, plus Declarative Spec Builder parity.
3. **`[M2-03]` Online vLLM / SGLang `torch.compile` Runtime Hook (`area:fx-frontend`)**
   - Zero-intrusion `roofsim_capture_backend` plugin dumping portable `.simgraph.json` from live GPU runs (including Piecewise CUDA Graph capture).
4. **`[M2-04]` Lightweight Structural Coverage Test Matrix (`area:qa`)**
   - Agent B builds & runs 4 compact reference architectures covering all core primitives:
     - Mini Dense GQA (Llama/Qwen style)
     - Mini Sparse MoE (Qwen-MoE/Mixtral style)
     - Mini MLA + Sparse/Hybrid Attention (DeepSeek style)
     - Mini Multimodal VLM (ViT + Projector + LLM)
   - Cross-chip (B300 / H200 / H100 / H20) & cross-parallelism (TP/EP/P-D) invariant assertions.

---

## Milestone M3: ComfyUI-Style Dual-Canvas Studio GUI (`area:gui`)
1. **`[M3-01]` FastAPI Headless Simulation & Graph-Edit API (`area:gui`)**
   - REST endpoints for validating/editing `cluster_hardware.json`, applying `graph_patch.json` fuse/unfuse operations, running L1 simulation, and streaming exports.
2. **`[M3-02]` React + React Flow Dual-Canvas Studio (`web/`) (`area:gui`)**
   - Canvas 1: Hardware & Network Topology Editor (drag machines/gateways/storage, wire NVLink/RoCE/IB links, tag P/D roles).
   - Canvas 2: Layer-Template Folded Compute Graph & Custom Fusion Editor (add/delete/edit nodes, lasso-select to fuse/unfuse, live bottleneck heat coloring).
   - Live Inspector: Roofline scatter plot, stacked breakdown, HBM check, cost/discount table, and 1-click exports.

---

## Milestone M4: Framework-Wide Model Suite & Phase 2 End-to-End DES
1. **`[M4-01]` Full vLLM / SGLang Model Compatibility Test Suite (`area:qa`)**
   - Expand regression coverage across mainstream production model families in vLLM and SGLang.
2. **`[M4-02]` Phase 2 Request-Level DES Engine (`area:des`)**
   - Implement `StepCostOracle`-backed Discrete-Event Simulator (Gateway → CPU Tokenizer → Continuous Batching / Chunked Prefill / Radix Cache → P-node → KV Fabric → D-node) for TTFT/TPOT concurrency sweep & SLO inflection prediction.
