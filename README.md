# RoofSim

**RoofSim** is a framework-agnostic LLM inference Roofline, multi-stream DAG, and cluster topology performance simulator.

It decouples **model computation graphs** (`torch.fx` / `torch.export` offline capture, live vLLM / SGLang `torch.compile` hook dumps, or declarative model specs), **hierarchical hardware & network cluster topologies** (`nodes[] + links[]`), **parallelism & runtime fusion passes**, and **workloads** into clean JSON/Python contracts—replacing fragile single-model spreadsheets with a general, reproducible engineering simulator.

## Core Design Pillars

1. **Unified Canonical IR (`SimGraph` / `.simgraph.json`)**:
   - **Offline Frontend**: Zero-GPU `FakeTensor` + `torch.fx` / `torch.export` capture with pluggable `aten` / `vLLM` / `SGLang` op adapters, plus a lightweight declarative Spec Builder.
   - **Online Runtime Hook**: Lightweight `torch.compile` backend collector for real Linux GPU vLLM/SGLang runs that dumps portable `.simgraph.json` files for offline sweeps.
2. **Pluggable Lowering & Parallelism Passes**:
   - Automatic `TP / DP / EP / PP / CP` sharding and collective injection (`AllReduce`, `AllToAll`, `SendRecv`, `P2D_KV_Transfer`).
   - Configurable runtime fusion presets (e.g., `sglang_megamoe`, `deepep_unfused`, `vllm_default`) and user-defined JSON fusion patches (`graph_patch.json`).
3. **Dual-Mode Physical Cost Model**:
   - **Default (Strict Physical Roofline)**: Zero magic numbers—3-way/4-way physical bounds (`Compute(dtype)`, `HBM`, `Interconnect α+β`, optional `Launch` floor & SM contention).
   - **Calibrated Mode (Optional)**: Plug in measured efficiency curves `η(M, N, K)` to predict real-world latency and generate automatic *Theoretical Roofline vs. Measured* Gap reports.
4. **Topology-Aware Hierarchical Cluster Model**:
   - `Chip` (native vs. dequant precision capabilities) → `Node` (GPU / HBM / CPU / DDR / PCIe / intra-node NVLink) → `Inter-Node Fabric` (IB / RoCE latency, bandwidth, oversubscription) → optional L3 KV storage & pricing.
   - Native support for **heterogeneous P/D node pools** and automatic intra-node vs. inter-node collective routing.
5. **Two-Step Delivery + Phase 2 Extension**:
   - **Step 1 (Headless Core)**: Python SDK + CLI + FastAPI + multi-format exporters (Terminal / JSON / CSV / Perfetto Trace / Excel / Interactive HTML).
   - **Step 2 (Node-Graph Studio GUI)**: ComfyUI-style dual-canvas web editor (Hardware/Network Topology Canvas + Layer-Template Folded Compute Graph & Fusion Editor) backed by the exact same JSON schemas.
   - **Phase 2 Ready**: Reserved `StepCostOracle` interface for request-level Discrete-Event Simulation (Continuous Batching, Chunked Prefill, Radix Cache, P/D queues, TTFT/TPOT inflection points).

## Quick Start (M0 Bootstrap)

Core schema checks and smoke tests run on pure standard-library Python (no GPU or PyTorch required for `.simgraph.json` / spec workflows):

```bash
# Run bootstrap smoke tests
python -m unittest discover -s tests -v

# Inspect CLI help
python -m roofsim.cli --help

# Validate sample configs
python -m roofsim.cli validate configs/hardware/cluster_b300_single_node.json configs/deployments/pd_dep4_megamoe.json configs/workloads/sweep_prefill_decode.json
```

Optional extras when installing in a virtualenv:

```bash
python -m venv .venv
# Core + PyTorch FX frontend + FastAPI server + Dev tools
pip install -e ".[fx,server,dev]"
```

## Local test environment

Run local tests in a **dedicated** conda env, not the maintainer's shared SGLang
environment (agents must never modify that one). The reference env is called
`roofsim-dev` (on the maintainer's host it lives at
`/mnt/cpfs/zbl-cpfs-new/USERS/miyaa/work/envs/roofsim-dev`; that path is host-specific).
To create an equivalent one:

```bash
conda create -p /path/to/envs/roofsim-dev python=3.12 -y
PY=/path/to/envs/roofsim-dev/bin/python
# RoofSim + extras (pypi.org is slow from some hosts; a mirror helps)
$PY -m pip install -e ".[dev,server,yaml,schema]" openpyxl -i https://mirrors.aliyun.com/pypi/simple/
# SGLang for the production model suite (pins torch 2.14.1+cu130, sglang-kernel 0.4.9, transformers 5.19)
$PY -m pip install "sglang==0.5.22" -i https://mirrors.aliyun.com/pypi/simple/ \
    --extra-index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu130
$PY -m pip check
```

- **Installed:** RoofSim (editable) with `dev,server,yaml,schema`, `openpyxl` (enables the
  xlsx cell-value test), `sglang` + `torch` (enables the FX frontend tests and
  `tests/model_suite`, see [docs/MODEL_SUITE.md](docs/MODEL_SUITE.md)).
- **Not installed:** vLLM. The 10 vLLM model-suite tests skip here; they run in a
  separate `roofsim-vllm` env (`vllm==0.34.0`), see
  [docs/MODEL_SUITE.md](docs/MODEL_SUITE.md#running-the-vllm-suite).
- Run: `$PY -m pytest` and `/path/to/envs/roofsim-dev/bin/ruff check src tests scripts`.
- **Agents** get this env through `runtime.python_bin` in the gitignored
  `configs/agents/agents.local.json` (template: `configs/agents/agents.local.example.json`);
  the lint gate uses the `ruff` next to that interpreter.

## RoofSim Studio (web GUI)

A dual-canvas React Studio in [`web/`](web/README.md) talks only to the headless API ([docs/API.md](docs/API.md)):

```bash
pip install -e ".[server]"
cd web && npm ci && npm run build && cd ..
roofsim serve                 # http://127.0.0.1:8000/ serves web/dist, API under /api/v1
# dev: `roofsim serve --dev` + `cd web && npm run dev` (http://localhost:5173, proxies /api)
```

## Multi-Agent GitHub Development

This repository follows a 4-Agent workflow (**Agent A**: Manager, **Agent B**: QA/Issue Reporter, **Agent C**: Issue Claim & Fixer, **Agent D**: Verifier & Linked PR Submitter). See:
- [AGENTS.md](AGENTS.md) — Rules, state machine, branch & label contracts.
- [docs/MULTI_AGENT_WORKFLOW.md](docs/MULTI_AGENT_WORKFLOW.md) — Operational playbook & agent prompt templates.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Detailed technical specification.
- [docs/LIVE_CAPTURE.md](docs/LIVE_CAPTURE.md) — Live capture: which phases run through a real engine and how.
- [docs/ROADMAP.md](docs/ROADMAP.md) — Milestone breakdown (`M0`–`M4`).
