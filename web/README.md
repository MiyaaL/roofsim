# RoofSim Studio (`web/`, M3-02)

A React + React Flow dual-canvas GUI over the headless `/api/v1` API
([`docs/API.md`](../docs/API.md), `src/roofsim/api/app.py`). It edits the five v0.1
documents (`graph`, `hardware`, `deployment`, `workload`, `graph_patch`) and asks the
API for everything numeric: validation, rank routes, lowering, fusion, simulation,
sweeps and exports. The bundle is fully offline (no CDN, web fonts, analytics or
external URLs).

> **Not visually verified.** No browser is available on the development host: a
> one-off `npx playwright install chromium` timed out (240 s, nothing downloaded), so
> there is no Playwright e2e suite and the UI has **never been rendered in a real
> browser** by the implementer. Behaviour is covered by jsdom component tests
> (React Flow does render nodes/edges there thanks to measurement stubs), but layout,
> styling and drag interactions have not been looked at.

## Run

```bash
# prerequisites: Node 22 + npm, and the Python package with the server extra
pip install -e ".[server]"            # from the repo root
cd web && npm ci

# development: API on :8000 (CORS for Vite), Vite on :5173 proxying /api -> 127.0.0.1:8000
roofsim serve --dev &                 # from the repo root
npm run dev                           # http://localhost:5173

# production: build once, served by the API at /
npm run build                         # -> web/dist (gitignored)
roofsim serve                         # http://127.0.0.1:8000/  (or --static web/dist)
```

Quality gates (same as the CI `web` job):

```bash
npm ci && npm run lint && npm run typecheck && npm test && npm run build
```

Real-browser layout tests (Playwright, `web/e2e/`): they start `roofsim serve`
on a free loopback port serving `web/dist` and assert geometry (hidden tab
panels, Canvas 2 overlaps, Inspector overflow) at 1280×800, 1555×977 and
2560×1272 for every bundled sample graph — jsdom performs no layout.

```bash
npx playwright install chromium        # once
npm run build && ROOFSIM_PYTHON=/path/to/python npm run e2e   # python with roofsim[server]; default: python3
ROOFSIM_E2E_SHOTS=/tmp/shots npm run e2e                     # also save a screenshot per tab
```

`npm run build` output (Vite 6, minified): `index.html` 0.4 kB, JS ≈ 408 kB
(≈ 132 kB gzip), CSS ≈ 26 kB (≈ 5 kB gzip); `dist/` ≈ 434 kB total. A small Vite
plugin (`vite.config.ts`) removes the `https://` scheme from documentation links that
React / React Flow embed in error-message strings, so `grep -r https\?:// dist` only
finds XML namespace identifiers.

## Architecture

```text
src/
  model/        pure document -> document functions (no React; eslint-enforced)
    types.ts      loose v0.1 typings with index signatures (unknown fields are kept)
    util.ts       immutable setIn/deleteIn/getIn, numeric type checks
    hardware.ts   cluster nodes/links/profiles edits, positions, chip/GPU info
    deployment.ts roles (bindings, tp/dp/ep/pp/cp), fusion preset, routes request
    graph.ts      folded view by layer_groups, positions, collapse, supernode members
    patch.ts      graph_patch fuse/unfuse bookkeeping (mirrors the API; tests pin it)
    layout.ts     deterministic longest-path layered layout (no layout dependency)
    history.ts    undo/redo with gesture coalescing
    results.ts    view helpers over /simulate|/sweep rows (no cost math)
  api/
    types.ts      hand-written response/request types
    client.ts     RoofSimClient: the single place handling {"error": {type, message, details}}
    __fixtures__/ real API responses recorded by scripts/record_fixtures.py
  store/        one zustand store: documents + history, API-derived views, UI state;
                every API failure -> toast (aborts are not errors)
  components/   TopBar, ClusterCanvas/ClusterPanel (Canvas 1), GraphCanvas/NodeInspector/
                FuseDialog (Canvas 2), Inspector + hand-written SVG charts, Toasts
```

* **Documents are the state.** Edits are pure functions from `src/model`; they spread the
  original object and override only what they change, so unknown fields (incl.
  `ui_layout`, `attributes`, vendor keys) survive load → edit → export byte-for-byte
  (`roundtrip.test.ts`). Every committed edit is an undo step (drags coalesce into one).
* **Positions** persist in `ui_layout` (`{x, y}` for nodes, `{collapsed}` for layer
  groups). Nodes without one get the deterministic layered layout. Supernodes and other
  API-created nodes in fused / lowered views are anchored on their members' positions.
* **API-derived views** (fused preview, lowered graph, routes) are cached by a structural
  key that ignores `ui_layout`, so moving nodes never refetches. Routes and lowering
  refresh debounced (350 ms) after committed edits; text fields commit on blur / Enter,
  never per keystroke. Simulations run only on **Run** / **Run sweep**, can be
  cancelled, and a new run aborts the previous one.
* **Canvas 2 views**: *Source* shows the document graph, or — when `graph_patch` has
  groups — the graph returned by `/graph/patch/fuse` (preset fusions are not applied
  there unless the patch un-fuses a preset group, which needs the preset to resolve).
  *Lowered* shows `/graph/lower` for the selected role (preset + patch + sharding).
  Bound colouring uses the selected result row: top-level ops from `ops`, supernode
  members from `records[i].result.op_results[].members`, each tagged with an icon and
  label (never colour alone).
* **API drift guard**: `web/scripts/record_fixtures.py` records real responses via
  `create_app()` + `TestClient`; `src/test/fixtures.ts` statically checks each body
  against `src/api/types.ts` (`satisfies`) and the tests replay them through the client.
  `tests/test_web_api_fixtures.py` (Python) fails when the committed fixtures no longer
  match the live API. Regenerate with
  `PYTHONPATH=src python3 web/scripts/record_fixtures.py`.

### Known API gaps (worked around, not changed)

* There is no patch-only "apply graph_patch" endpoint: the Source-view preview replays
  the last patch group through `/graph/patch/fuse`. A patch holding only `unfuse`
  entries has nothing to replay, so its effect is shown in the Lowered view only.
* `/graph/patch/fuse|unfuse` reject `unfuse` entries without a deployment (no preset to
  resolve them); the Studio sends the deployment only in that case.

## Dependencies

Runtime (bundled):

| Package | Why |
| :--- | :--- |
| `react`, `react-dom` (18) | UI framework required by the spec. |
| `@xyflow/react` (12) | Node/edge canvases (pan/zoom, drag, connect, lasso / shift multi-select) for both canvases. |
| `zustand` (5) | The single small store (no Redux); also what React Flow uses internally, so it adds almost nothing. |

Development only: `vite` + `@vitejs/plugin-react` (build/dev server), `typescript`
(strict typecheck), `vitest` + `jsdom` + `@testing-library/{react,dom,user-event,jest-dom}`
(unit and component tests), `eslint` + `@eslint/js` + `typescript-eslint` +
`eslint-plugin-react-hooks` + `globals` (lint), `@types/*`.

Charts (HBM gauge, stacked bound bars, log-log roofline) are hand-written SVG; no chart
library, layout library or fonts are used.
