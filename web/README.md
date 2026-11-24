# RoofSim Studio Web GUI (`web/`)

Scheduled for **Milestone M3-02** (Step 2, after Headless Core + FastAPI backend in `src/roofsim/api/` are green).

## Planned Stack & Dual-Canvas Architecture
- **Frontend**: React + TypeScript + Vite + `@xyflow/react` (React Flow)
- **Backend**: FastAPI (`src/roofsim/api/`) serving REST endpoints + compiled `web/dist/` static bundle via `roofsim serve`
- **Canvas 1 — Hardware & Network Topology**: Drag/drop machine nodes, gateways, and KV storage nodes; wire NVLink/IB/RoCE/Ethernet links; edit bandwidth/latency/pricing; assign P/D roles → edits `cluster_hardware.json` + `deployment.json`.
- **Canvas 2 — Compute Graph & Custom Fusion Editor**: Displays `SimGraph` folded by `layer_groups`. Double-click a layer template to inspect/add/delete/rewire ops and lasso-select nodes to **Fuse / Unfuse** → edits `graph_patch.json`, with live per-node bottleneck color coding (`compute` / `hbm` / `comm` / `launch`).
