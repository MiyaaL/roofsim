# RoofSim Headless HTTP API (`roofsim.api`, M3-01)

A stateless JSON API over the existing engine, backing the M3-02 dual-canvas Studio.
It is a **thin transport layer**: every number comes from the same functions as the CLI
(`roofsim simulate/sweep --format json`), and no validation, lowering or cost logic is
re-implemented.

```bash
pip install "roofsim[server]"          # fastapi + pydantic + uvicorn (optional extra)
roofsim serve                          # http://127.0.0.1:8000/api/docs (loopback only)
roofsim serve --dev                    # + CORS for the Vite dev server (http://localhost:5173)
roofsim serve --host 0.0.0.0 --port 9000 --static web/dist
```

* `import roofsim` / `import roofsim.api` work without the extra; `roofsim.api.create_app()`
  then raises `ImportError` with the `pip install roofsim[server]` hint, and `roofsim serve`
  exits 2. `info|validate|simulate|sweep` never need it. No module of `roofsim.api` imports torch.
* **Stateless**: every request carries the full v0.1 documents (the GUI owns them). No
  sessions, no database, only temp-dir writes (exports, removed before the response).
* **No arbitrary server paths**: `deployment.fusions.graph_patch_path` and string
  `efficiency_model.calibration_profile` values are rejected with 400 (pass the patch /
  calibration table inline). The only server files exposed are the allow-listed `schemas/`
  and `configs/{graphs,hardware,deployments,workloads}` samples.
* Endpoints are sync, so simulations run in the threadpool, off the event loop.
* OpenAPI: `/api/v1/openapi.json`; Swagger UI: `/api/docs`. With a static bundle
  (`--static`, default `web/dist` if present) `/` serves the SPA with `index.html`
  fallback; otherwise `/` returns a JSON pointer to the docs.

Python: `from roofsim.api import create_app; app = create_app(static_dir=None, cors_origins=None)`.
The transport-free operations live in `roofsim.api.service` (usable without FastAPI).

## Endpoints (prefix `/api/v1`)

| Method & path | Body | Returns |
| :--- | :--- | :--- |
| `GET /health` | – | `{status, version}` |
| `GET /meta` | – | `fusion_presets[{name, description}]`, `fusion_kinds`, `op_types`, `collective_kinds`, `parallel_axes`, `dtypes`, `export_formats`, `cost_modes`, `sweep_scenario_fields`, `max_sweep_points`, `document_kinds` |
| `GET /schemas` | – | `{schemas: [name]}` |
| `GET /schemas/{name}` | – | JSON Schema (`simgraph`, `cluster_hardware`, `deployment`, `workload`) |
| `GET /samples` | – | `{samples: {kind: [{name, file}]}}` |
| `GET /samples/{kind}/{name}` | – | bundled sample document |
| `POST /validate` | `{kind?, document}` | `{kind, valid, errors[]}` (same detector as `roofsim validate`) |
| `POST /hardware/routes` | `{hardware, role_bindings: {role: [binding]}, fabric_override?, p2d_pairs?}` | `{cluster_id, roles: {role: {n_ranks, placements[], collective_route, hourly_cost_cny}}, p2d_routes[{src_role, dst_role, route}]}` (P→D defaults to `prefill→decode`) |
| `POST /graph/lower` | `{graph, deployment, role?, bindings?, graph_patch?, hardware?}` | `{graph}` = `lower_graph(...)` |
| `POST /graph/patch/fuse` | `{graph, graph_patch?, group: {group_id, member_node_ids, fusion_kind?, comm_sm_fraction?}, deployment?}` | `{graph_patch, graph}` |
| `POST /graph/patch/unfuse` | `{graph, graph_patch?, group_id, deployment?}` | `{graph_patch, graph}` |
| `POST /graph/patch/apply` | `{graph, graph_patch?, deployment?}` | `{graph}` = graph with the patch (+ deployment preset) applied |
| `POST /graph/expand` | `{graph}` | `{graph}` = `expand_layer_groups()` |
| `POST /simulate` | `{graph, hardware, deployment, workload, scenario?, role?, mode?, bindings?, graph_patch?}` | `{format, records, summary, ops}` |
| `POST /sweep` | simulate body + `params: {key: [values]}`, `max_points?` | `{format, records, summary, ops, n_points, n_ok, n_error}` |
| `POST /export/{format}` | simulate body (sweep when `params` is non-empty) | file download (`json|csv|perfetto|xlsx|html`; `?csv_table=ops|summary`) |

### Result documents

`records` is exactly the `records` list of the CLI `results.json` (`format =
roofsim.results.v0.1`, one `SimulationRecord` per scenario / sweep point, incl. the full
`StepSimulationResult` with per-op `op_results`, metrics and trace events); the CLI and
API share `roofsim.api.service.simulate_records` / `sweep_records`, so they cannot drift.
Non-finite floats are emitted as `null` (strict JSON). `summary` / `ops` are the
exporter rows (`roofsim.exporters.result_to_rows` / `op_rows`): per-op `bound_type`,
`t_*_ms`, `arithmetic_intensity`, `achieved_tflops`, … — ready for the canvas colouring.

### Graph-patch editing

`fuse` appends the group to `graph_patch.fusion_groups` (removing it from `unfuse`) and
returns the patch plus `graph` with the patch applied through `FusionPass` only (preset
from `deployment.fusions` when given, else `none`; no sharding). `graph` may be the
original graph or a graph returned by a previous fuse/unfuse call. `unfuse` removes a
patch group, or — for a preset-created supernode — appends its id to `graph_patch.unfuse`.
Fusing with a patch and then calling `/graph/lower` with the same patch gives the same
supernodes as `lower_graph(graph, deployment, role, graph_patch=patch)`.

`apply` returns just `{graph}`: the patch applied exactly as fuse/unfuse apply it after
editing (same `FusionPass`-only code path). `graph` may be the original graph or any graph
returned by fuse/unfuse/apply (every `graph_patch` supernode is undone first, so the result
only depends on the source graph and the patch). An empty / `null` patch applies only the
preset (`none` without a deployment ⇒ the graph is returned unchanged). `deployment` only
contributes its `fusions` block; `graph_patch_path` stays rejected.

**`unfuse` entries need a deployment.** `graph_patch.unfuse` names preset-created groups,
so for `fuse`, `unfuse` and `apply` an `unfuse` entry that is not a supernode of the
request `graph` can only be resolved with the preset. Without a `deployment` such a
request fails with **400** `deployment_required`, `details.group_ids` listing the
offending ids. With a deployment, an id the preset does not create either is a plain
400 `domain_error`.

### Sweep parameters

`params` keys use the CLI `--param` grammar: `batch_size_per_gpu|context_len|new_input_len`,
`roles.<role>.<field>`, `fusions.<field>`, or a graph symbol. Values are integers, booleans
or comma-free strings. Failing points are `status = "error"` records. The cartesian
product (`scenarios × Π len(values)`) is capped at `max_points` (default 512; a request
may lower but never raise the server cap) → **422** `sweep_too_large`.

## Error contract

| Status | When | Body |
| :--- | :--- | :--- |
| 400 | Domain error: invalid / wrong-kind document, invalid patch or group (unknown ids, overlap, cross-layer-group, cycle), unknown preset / scenario / role, rank mismatch, unbound symbols, disallowed server path | `{"error": {"type", "message", "details"?}}`; `type` ∈ `invalid_document`, `usage_error`, `unbound_symbols` (`details.symbols`), `deployment_required` (`details.group_ids`), `domain_error` |
| 404 | Unknown schema / sample / export format / route (incl. path-traversal attempts) | `{"error": {"type": "not_found", "message"}}` |
| 422 | Malformed body (pydantic) or sweep over the cap | `{"error": {"type": "request_validation" \| "sweep_too_large", "message", "details"}}` |
| 500 | Anything else | `{"error": {"type": "internal_error", "message": "Internal server error"}}` (no stack trace) |

OOM is a normal 200 result with `records[i].result.oom = true`.

## curl examples

```bash
API=http://127.0.0.1:8000/api/v1
S=$(mktemp -d)
for k in graphs/mini_sparse_moe hardware/cluster_b300_single_node \
         deployments/pd_dep4_megamoe workloads/sweep_prefill_decode; do
  curl -s $API/samples/$k > $S/$(basename $k).json
done
SIM=$(jq -n --slurpfile g $S/mini_sparse_moe.json --slurpfile h $S/cluster_b300_single_node.json \
  --slurpfile d $S/pd_dep4_megamoe.json --slurpfile w $S/sweep_prefill_decode.json \
  '{graph:$g[0], hardware:$h[0], deployment:$d[0], workload:$w[0]}')

curl -s $API/health
curl -s $API/meta | jq '.fusion_presets'
curl -s $API/schemas
curl -s $API/schemas/simgraph | jq '.title'
curl -s $API/samples | jq '.samples.graphs'
curl -s $API/samples/graphs/mini_sparse_moe | jq '.graph_id'
curl -s -X POST $API/validate -H 'content-type: application/json' \
  -d "$(jq -n --slurpfile d $S/pd_dep4_megamoe.json '{kind:"deployment", document:$d[0]}')"
curl -s -X POST $API/hardware/routes -H 'content-type: application/json' \
  -d "$(jq -n --slurpfile h $S/cluster_b300_single_node.json \
        '{hardware:$h[0], role_bindings:{prefill:["node-0:0-3"], decode:["node-0:4-7"]}}')"
curl -s -X POST $API/graph/lower -H 'content-type: application/json' \
  -d "$(echo "$SIM" | jq '{graph, deployment, role:"decode"}')" | jq '.graph.nodes | length'
curl -s -X POST $API/graph/patch/fuse -H 'content-type: application/json' \
  -d "$(echo "$SIM" | jq '{graph, group:{group_id:"qkv_attn", member_node_ids:["dec_qkv_proj","dec_gqa_attn"]}}')" \
  > $S/fused.json && jq '.graph_patch' $S/fused.json
curl -s -X POST $API/graph/patch/unfuse -H 'content-type: application/json' \
  -d "$(jq '{graph, graph_patch, group_id:"qkv_attn"}' $S/fused.json)" | jq '.graph_patch'
curl -s -X POST $API/graph/patch/apply -H 'content-type: application/json' \
  -d "$(jq --slurpfile g $S/mini_sparse_moe.json '{graph:$g[0], graph_patch}' $S/fused.json)" \
  | jq '[.graph.nodes[] | select(.op_type=="fused_supernode") | .node_id]'      # ["qkv_attn"]
curl -s -X POST $API/graph/patch/apply -H 'content-type: application/json' \
  -d "$(echo "$SIM" | jq '{graph, deployment, graph_patch:{unfuse:["dec_grouped_experts__megamoe"]}}')" \
  | jq '[.graph.nodes[] | select(.op_type=="fused_supernode")] | length'       # 0: preset group un-fused
curl -s -X POST $API/graph/patch/apply -H 'content-type: application/json' \
  -d "$(echo "$SIM" | jq '{graph, graph_patch:{unfuse:["dec_grouped_experts__megamoe"]}}')" \
  | jq '.error.type'                                                              # "deployment_required"
curl -s -X POST $API/graph/expand -H 'content-type: application/json' \
  -d "$(echo "$SIM" | jq '{graph}')" | jq '.graph.nodes | length'
curl -s -X POST $API/simulate -H 'content-type: application/json' -d "$SIM" \
  | jq '.records[] | {scenario, role, step_ms: .metrics.step_ms, oom: .result.oom}'
curl -s -X POST $API/sweep -H 'content-type: application/json' \
  -d "$(echo "$SIM" | jq '. + {params:{batch_size_per_gpu:[1,4,16], "roles.decode.ep":[4]}}')" \
  | jq '{n_points, n_ok, n_error}'
curl -s -X POST "$API/export/xlsx" -H 'content-type: application/json' -d "$SIM" -OJ   # report.xlsx
```
