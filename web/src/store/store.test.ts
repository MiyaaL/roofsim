import { describe, expect, it, vi } from 'vitest';
import { createStudioStore, previewKey } from './store';
import { RoofSimClient } from '../api/client';
import { fakeFetch } from '../test/fakeApi';
import { F, blobText } from '../test/fixtures';
import { moveClusterNode } from '../model/hardware';
import { setRoleAxis } from '../model/deployment';

function setup(overrides?: Parameters<typeof fakeFetch>[0]) {
  const f = fakeFetch(overrides);
  const download = vi.fn();
  const store = createStudioStore({ client: new RoofSimClient('/api/v1', f.fetchImpl), download, debounceMs: 5 });
  return { store, calls: f.calls, download, s: () => store.getState() };
}

const wait = (ms = 20) => new Promise((r) => setTimeout(r, ms));

describe('studio store', () => {
  it('init + default samples load the four documents and reset history', async () => {
    const { s } = setup();
    await s().init();
    await s().loadDefaultSamples();
    const d = s().docs();
    expect(d.graph).toEqual(F.sampleGraph.body);
    expect(d.hardware).toEqual(F.sampleHardware.body);
    expect(d.graph_patch).toBeNull();
    expect(s().history.past).toHaveLength(0);
    expect(s().role).toBe('decode');
    expect(s().meta?.fusion_kinds).toEqual(F.meta.body.fusion_kinds);
  });

  it('edits go through undo/redo; drag gestures coalesce until sealed', async () => {
    const { s } = setup();
    await s().loadDefaultSamples();
    const orig = s().docs().hardware;
    s().edit('hardware', (h) => moveClusterNode(h, 'node-0', { x: 1, y: 1 }), 'drag');
    s().edit('hardware', (h) => moveClusterNode(h, 'node-0', { x: 2, y: 2 }), 'drag');
    s().sealHistory();
    s().edit('deployment', (d) => setRoleAxis(d, 'decode', 'tp', 2));
    expect(s().history.past).toHaveLength(2);
    s().undo();
    expect(s().docs().deployment!.roles.decode!.tp).toBe(1);
    s().undo();
    expect(s().docs().hardware).toBe(orig);
    s().redo();
    expect(s().docs().hardware!.cluster_nodes[0]!.ui_layout).toEqual({ x: 2, y: 2 });
    // no-op edits record nothing
    const before = s().history;
    s().edit('hardware', (h) => h);
    expect(s().history).toBe(before);
  });

  it('import rejects invalid JSON with a toast and accepts objects', () => {
    const { s } = setup();
    s().importDocument('workload', '{nope');
    expect(s().toasts.at(-1)!.title).toMatch(/not valid JSON/);
    s().importDocument('workload', '[1]');
    expect(s().toasts.at(-1)!.message).toMatch(/JSON object/);
    s().importDocument('workload', JSON.stringify({ ...F.sampleWorkload.body, x_extra: 1 }));
    expect(s().docs().workload!.x_extra).toBe(1);
  });

  it('export downloads the document verbatim (unknown fields included)', async () => {
    const { s, download } = setup();
    await s().loadDefaultSamples();
    s().importDocument('hardware', JSON.stringify({ ...F.sampleHardware.body, x_keep: { a: 1 } }));
    s().exportDocument('hardware');
    const [blob, name] = download.mock.calls[0]!;
    expect(name).toBe('b300-single-node-8gpu.hardware.json');
    s().setDocument('graph_patch', { schema_version: '0.1', fusion_groups: [], unfuse: [] });
    s().exportDocument('graph_patch');
    expect(download.mock.calls[1]![1]).toBe('graph_patch.json');
    expect(JSON.parse(await blobText(blob as Blob))).toEqual({ ...F.sampleHardware.body, x_keep: { a: 1 } });
  });

  it('validateAll calls /validate per document kind', async () => {
    const { s, calls } = setup();
    await s().loadDefaultSamples();
    await s().validateAll();
    const kinds = calls.filter((c) => c.path === '/api/v1/validate').map((c) => (c.body as { kind: string }).kind).sort();
    expect(kinds).toEqual(['cluster_hardware', 'deployment', 'simgraph', 'workload']);
    expect(s().validation.status).toBe('done');
  });

  it('routes refresh is debounced and follows deployment edits', async () => {
    const { s, calls } = setup();
    await s().loadDefaultSamples();
    await s().refreshRoutes();
    expect(s().routes.data).toEqual(F.routes.body);
    const n = calls.length;
    for (let i = 2; i <= 5; i += 1) s().edit('deployment', (d) => setRoleAxis(d, 'decode', 'tp', i));
    await wait(40);
    expect(calls.slice(n).filter((c) => c.path === '/api/v1/hardware/routes')).toHaveLength(0); // tp/dp/... are not part of the routes key
    s().edit('deployment', (d) => ({ ...d, roles: { ...d.roles, decode: { ...d.roles.decode!, node_bindings: ['node-0:4-5'] } } }));
    s().edit('deployment', (d) => ({ ...d, roles: { ...d.roles, decode: { ...d.roles.decode!, node_bindings: ['node-0:4-6'] } } }));
    await wait(40);
    expect(calls.slice(n).filter((c) => c.path === '/api/v1/hardware/routes')).toHaveLength(1);
  });

  it('routes errors are kept inline (not a toast)', async () => {
    const { s } = setup({ 'POST /api/v1/hardware/routes': () => F.routesError });
    await s().loadDefaultSamples();
    await s().refreshRoutes();
    expect(s().routes).toMatchObject({ status: 'error', error: "Unknown cluster node 'node-9'" });
    expect(s().toasts).toHaveLength(0);
  });

  it('fuse stores the API patch + fused graph preview, unfuse restores it', async () => {
    const { s, calls } = setup();
    await s().loadDefaultSamples();
    expect(await s().fuse({ group_id: 'qkv_attn', member_node_ids: ['dec_qkv_proj', 'dec_gqa_attn'], fusion_kind: 'compute_hbm' })).toBe(true);
    expect(s().docs().graph_patch).toEqual(F.fuse.body.graph_patch);
    expect(s().fused[previewKey(s().docs())!]).toEqual(F.fuse.body.graph);
    // No preset needed for a pure patch group: deployment is not sent.
    expect(Object.keys(calls.at(-1)!.body as object).sort()).toEqual(['graph', 'group']);
    expect(await s().unfuse('qkv_attn')).toBe(true);
    expect(s().docs().graph_patch).toEqual(F.unfuse.body.graph_patch);
    s().undo();
    expect(s().docs().graph_patch).toEqual(F.fuse.body.graph_patch);
  });

  it('a 400 from fuse leaves documents untouched and raises a toast', async () => {
    const { s } = setup({ 'POST /api/v1/graph/patch/fuse': () => F.fuseError });
    await s().loadDefaultSamples();
    expect(await s().fuse({ group_id: 'bad', member_node_ids: ['no_such_node'] })).toBe(false);
    expect(s().docs().graph_patch).toBeNull();
    expect(s().toasts.at(-1)).toMatchObject({ title: 'Fuse failed', status: 400, type: 'domain_error' });
  });

  it('unfusing a preset supernode sends the deployment (preset) to the API', async () => {
    const { s, calls } = setup();
    await s().loadDefaultSamples();
    await s().unfuse('dec_grouped_experts__megamoe');
    expect(calls.at(-1)!.path).toBe('/api/v1/graph/patch/unfuse');
    expect(calls.at(-1)!.body).toHaveProperty('deployment');
  });

  it('patch preview is one /graph/patch/apply call with the whole patch (no deployment for pure groups)', async () => {
    const { s, calls } = setup();
    await s().loadDefaultSamples();
    s().setDocument('graph_patch', F.apply.request.graph_patch as never);
    await wait();
    const applies = calls.filter((c) => c.path === '/api/v1/graph/patch/apply');
    expect(applies).toHaveLength(1);
    expect(calls.some((c) => c.path === '/api/v1/graph/patch/fuse')).toBe(false);
    expect(Object.keys(applies[0]!.body as object).sort()).toEqual(['graph', 'graph_patch']);
    expect((applies[0]!.body as { graph_patch: unknown }).graph_patch).toEqual(F.apply.request.graph_patch);
    expect(s().fused[previewKey(s().docs())!]).toEqual(F.apply.body.graph);
    expect(s().preview.status).toBe('idle');
    // cached: a further edit-free refresh does not call the API again
    await s().refreshPreview();
    expect(calls.filter((c) => c.path === '/api/v1/graph/patch/apply')).toHaveLength(1);
  });

  it('an unfuse-only patch is previewed with the deployment (preset)', async () => {
    const { s, calls } = setup();
    await s().loadDefaultSamples();
    s().setDocument('graph_patch', F.applyUnfusePreset.request.graph_patch as never);
    await wait();
    const apply = calls.filter((c) => c.path === '/api/v1/graph/patch/apply').at(-1)!;
    expect(apply.body).toMatchObject({ graph_patch: { unfuse: ['dec_grouped_experts__megamoe'] }, deployment: F.sampleDeployment.body });
    expect(s().fused[previewKey(s().docs())!]).toEqual(F.applyUnfusePreset.body.graph);
    expect(s().preview).toMatchObject({ status: 'idle', error: null });
    expect(s().toasts).toHaveLength(0);
  });

  it('an unfuse-only patch without a deployment surfaces deployment_required as a toast', async () => {
    const { s, calls } = setup();
    await s().loadDefaultSamples();
    s().setDocument('deployment', null);
    s().setDocument('graph_patch', F.applyDeploymentRequired.request.graph_patch as never);
    await wait();
    const apply = calls.filter((c) => c.path === '/api/v1/graph/patch/apply').at(-1)!;
    expect('deployment' in (apply.body as object)).toBe(false);
    const msg = F.applyDeploymentRequired.body.error.message;
    expect(s().preview).toMatchObject({ status: 'error', error: msg });
    expect(s().toasts.at(-1)).toMatchObject({ title: 'graph_patch preview', status: 400, type: 'deployment_required', details: { group_ids: ['dec_grouped_experts__megamoe'] } });
    expect(s().fused).toEqual({});
  });

  it('reloading the graph keeps the patch and re-applies it through the API', async () => {
    const { s, calls } = setup();
    await s().loadDefaultSamples();
    expect(await s().fuse({ group_id: 'qkv_attn', member_node_ids: ['dec_qkv_proj', 'dec_gqa_attn'], fusion_kind: 'compute_hbm' })).toBe(true);
    expect(calls.some((c) => c.path === '/api/v1/graph/patch/apply')).toBe(false); // fuse response is cached
    await s().loadSample('graph', 'mini_sparse_moe');
    expect(s().fused).toEqual({});
    await wait();
    expect(calls.filter((c) => c.path === '/api/v1/graph/patch/apply')).toHaveLength(1);
    expect(s().fused[previewKey(s().docs())!]).toEqual(F.apply.body.graph);
    s().importDocument('graph', JSON.stringify(F.sampleGraph.body));
    await wait();
    expect(calls.filter((c) => c.path === '/api/v1/graph/patch/apply')).toHaveLength(2);
    expect(s().preview.status).toBe('idle');
  });

  it('runSimulation sends mode/scenario, picks the role row, and supersedes earlier runs', async () => {
    let release: () => void = () => {};
    const gate = new Promise<void>((r) => (release = r));
    let n = 0;
    const { s, calls } = setup({
      'POST /api/v1/simulate': async () => {
        n += 1;
        if (n === 1) await gate;
        return F.simulate;
      },
    });
    await s().loadDefaultSamples();
    s().setCostMode('calibrated');
    s().setScenario('decode_32k_bs16');
    const first = s().runSimulation();
    const second = s().runSimulation();
    expect(calls.filter((c) => c.path === '/api/v1/simulate')[0]!.signal!.aborted).toBe(true);
    release();
    await Promise.all([first, second]);
    const body = calls.filter((c) => c.path === '/api/v1/simulate').at(-1)!.body as Record<string, unknown>;
    expect(body.mode).toBe('calibrated');
    expect(body.scenario).toBe('decode_32k_bs16');
    expect('graph_patch' in body).toBe(false);
    expect(s().simulation.status).toBe('ok');
    expect(s().simulation.data!.summary[s().simulation.rowIndex]!.role).toBe('decode');
    expect(s().toasts).toHaveLength(0); // aborted run is not an error
  });

  it('setRole follows with the results row of that role (issue #55)', async () => {
    const { s } = setup();
    await s().loadDefaultSamples();
    await s().runSimulation();
    const sum = s().simulation.data!.summary;
    expect(sum[s().simulation.rowIndex]!.role).toBe('decode');
    s().setRole('prefill');
    expect(s().role).toBe('prefill');
    expect(sum[s().simulation.rowIndex]!.role).toBe('prefill');
    s().setRole('decode');
    expect(sum[s().simulation.rowIndex]!.role).toBe('decode');
    // A role without a row keeps the current row.
    const before = s().simulation.rowIndex;
    s().setRole('nope');
    expect(s().simulation.rowIndex).toBe(before);
  });

  it('cancelSimulation aborts the in-flight request without an error', async () => {
    const { s, calls } = setup({ 'POST /api/v1/simulate': () => new Promise(() => {}) });
    await s().loadDefaultSamples();
    void s().runSimulation();
    expect(s().simulation.status).toBe('loading');
    s().cancelSimulation();
    expect(calls.at(-1)!.signal!.aborted).toBe(true);
    expect(s().simulation.status).toBe('idle');
    expect(s().toasts).toHaveLength(0);
  });

  it('simulation errors are surfaced (toast + panel state)', async () => {
    const { s } = setup({ 'POST /api/v1/simulate': () => F.error400Unbound });
    await s().loadDefaultSamples();
    await s().runSimulation();
    expect(s().simulation).toMatchObject({ status: 'error', error: expect.stringMatching(/Unbound/) });
    expect(s().toasts.at(-1)).toMatchObject({ type: 'unbound_symbols', details: { symbols: ['H'] } });
  });

  it('sweep + export use the last request', async () => {
    const { s, calls, download } = setup({
      'POST /api/v1/export/json': () => new Response('{}', { status: 200, headers: { 'content-disposition': 'attachment; filename="results.json"' } }),
    });
    await s().loadDefaultSamples();
    await s().runSweep({ batch_size_per_gpu: [1, 16] });
    expect(s().simulation.kind).toBe('sweep');
    await s().exportResults('json');
    const exp = calls.at(-1)!;
    expect(exp.path).toBe('/api/v1/export/json');
    expect((exp.body as { params: unknown }).params).toEqual({ batch_size_per_gpu: [1, 16] });
    expect(download.mock.calls[0]![1]).toBe('results.json');
  });

  it('lowered view is fetched for the selected role and not refetched on layout-only edits', async () => {
    const { s, calls } = setup();
    await s().loadDefaultSamples();
    s().setGraphView('lowered');
    await wait();
    expect(s().lowered.data).toEqual(F.lowerDecode.body.graph);
    const lowerCalls = () => calls.filter((c) => c.path === '/api/v1/graph/lower');
    expect((lowerCalls()[0]!.body as { role: string }).role).toBe('decode');
    s().edit('graph', (g) => ({ ...g, nodes: g.nodes.map((n, i) => (i === 0 ? { ...n, ui_layout: { x: 1, y: 1 } } : n)) }));
    await wait();
    expect(lowerCalls()).toHaveLength(1);
  });
});

describe('studio store: gestures', () => {
  it('keyboard delete of a node + its link is one undo step', async () => {
    const { s } = setup();
    await s().loadDefaultSamples();
    const { removeClusterNode, removeLink } = await import('../model/hardware');
    const before = s().docs().hardware;
    s().edit('hardware', (h) => removeClusterNode(h, 'gw-0'), 'delete-selection');
    s().edit('hardware', (h) => removeLink(h, 'link-gw-node0'), 'delete-selection');
    s().sealHistory();
    s().undo();
    expect(s().docs().hardware).toBe(before);
  });
});
