/**
 * Client tests against recorded *real* API responses (see web/scripts/record_fixtures.py).
 * The fixtures module statically checks every body against the client types;
 * these tests check the runtime behaviour, especially the error contract.
 */
import { describe, expect, it } from 'vitest';
import { ApiError, parseErrorBody, RoofSimClient, stripNull } from './client';
import { F } from '../test/fixtures';
import { fakeFetch, toResponse } from '../test/fakeApi';
import { BOUND_TYPES } from './types';

const make = (o?: Parameters<typeof fakeFetch>[0]) => {
  const f = fakeFetch(o);
  return { client: new RoofSimClient('/api/v1', f.fetchImpl), calls: f.calls };
};

describe('RoofSimClient (recorded fixtures)', () => {
  it('GET endpoints return the recorded bodies', async () => {
    const { client } = make();
    expect(await client.health()).toEqual(F.health.body);
    const meta = await client.meta();
    expect(meta.fusion_presets.map((p) => p.name)).toContain('sglang_megamoe');
    expect(meta.cost_modes).toEqual(['roofline_ideal', 'calibrated']);
    const s = await client.samples();
    expect(Object.keys(s.samples).sort()).toEqual(['deployments', 'graphs', 'hardware', 'workloads']);
    const g = await client.sample('graphs', 'mini_sparse_moe');
    expect(g).toEqual(F.sampleGraph.body);
  });

  it('POST endpoints send JSON bodies to the documented paths', async () => {
    const { client, calls } = make();
    const graph = F.sampleGraph.body;
    const dep = F.sampleDeployment.body;
    await client.validate(dep, 'deployment');
    await client.routes({ hardware: F.sampleHardware.body, role_bindings: { decode: ['node-0:4-7'] } });
    await client.lower({ graph, deployment: dep, role: 'decode', graph_patch: null });
    await client.fuse({ graph, group: { group_id: 'g', member_node_ids: ['a', 'b'] }, deployment: null });
    await client.unfuse({ graph, group_id: 'g' });
    await client.apply({ graph, graph_patch: null, deployment: null });
    await client.expand(graph);
    expect(calls.map((c) => `${c.method} ${c.path}`)).toEqual([
      'POST /api/v1/validate',
      'POST /api/v1/hardware/routes',
      'POST /api/v1/graph/lower',
      'POST /api/v1/graph/patch/fuse',
      'POST /api/v1/graph/patch/unfuse',
      'POST /api/v1/graph/patch/apply',
      'POST /api/v1/graph/expand',
    ]);
    expect(calls[0]!.body).toEqual({ kind: 'deployment', document: dep });
    // null optionals are stripped so pydantic defaults apply (extra="forbid" bodies).
    expect(Object.keys(calls[2]!.body as object).sort()).toEqual(['deployment', 'graph', 'role']);
    expect(Object.keys(calls[3]!.body as object).sort()).toEqual(['graph', 'group']);
    expect(Object.keys(calls[5]!.body as object)).toEqual(['graph']);
  });

  it('simulate / sweep responses carry what the Studio renders', async () => {
    const { client } = make();
    const req = { graph: F.sampleGraph.body, hardware: F.sampleHardware.body, deployment: F.sampleDeployment.body, workload: F.sampleWorkload.body };
    const sim = await client.simulate(req);
    expect(sim.format).toBe('roofsim.results.v0.1');
    expect(sim.summary).toHaveLength(sim.records.length);
    for (const o of sim.ops) expect(BOUND_TYPES).toContain(o.bound_type);
    for (const r of sim.records) expect(typeof r.hardware?.hbm_bandwidth_tbps).toBe('number');
    const sw = await client.sweep({ ...req, params: { batch_size_per_gpu: [1, 16] } });
    expect(sw.n_points).toBe(sw.summary.length);
    expect(sw.n_error).toBe(sw.summary.filter((r) => r.status === 'error').length);
    expect(sw.summary.find((r) => r.status === 'error')!.error).toMatch(/node_bindings/);
  });

  it.each([
    ['400 domain_error', F.routesError, 400, 'domain_error', /Unknown cluster node/],
    ['400 domain_error (fuse)', F.fuseError, 400, 'domain_error', /unknown node ids/],
    ['400 deployment_required (apply)', F.applyDeploymentRequired, 400, 'deployment_required', /deployment .* must be supplied/],
    ['400 unbound_symbols', F.error400Unbound, 400, 'unbound_symbols', /Unbound symbolic/],
    ['404 not_found', F.error404, 404, 'not_found', /not found/],
    ['422 request_validation', F.error422, 422, 'request_validation', /Malformed/],
  ])('maps the %s error contract to ApiError', async (_n, rec, status, type, msg) => {
    const { client } = make({ 'POST /api/v1/simulate': () => rec });
    const err = await client
      .simulate({ graph: F.sampleGraph.body, hardware: F.sampleHardware.body, deployment: F.sampleDeployment.body, workload: F.sampleWorkload.body })
      .catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    const e = err as ApiError;
    expect(e.status).toBe(status);
    expect(e.type).toBe(type);
    expect(e.message).toMatch(msg);
    expect(e.details).toEqual(rec.body.error.details);
  });

  it('apply returns the recorded patched graph', async () => {
    const { client } = make();
    const res = await client.apply({ graph: F.sampleGraph.body, graph_patch: F.apply.request.graph_patch as never });
    expect(res.graph).toEqual(F.apply.body.graph);
    expect(res.graph.nodes.some((n) => n.node_id === 'qkv_attn' && n.op_type === 'fused_supernode')).toBe(true);
  });

  it('unbound_symbols details carry the symbols list', async () => {
    const { client } = make({ 'POST /api/v1/simulate': () => F.error400Unbound });
    const e = (await client.simulate({} as never).catch((x: unknown) => x)) as ApiError;
    expect(e.details).toEqual({ symbols: ['H'] });
  });

  it('non-JSON errors and network failures still become ApiError', async () => {
    const html = make({ 'GET /api/v1/meta': () => new Response('<h1>bad gateway</h1>', { status: 502 }) });
    const e1 = (await html.client.meta().catch((x: unknown) => x)) as ApiError;
    expect(e1).toBeInstanceOf(ApiError);
    expect([e1.status, e1.type]).toEqual([502, 'http_error']);
    expect(e1.message).toMatch(/HTTP 502/);
    const down = new RoofSimClient('/api/v1', async () => {
      throw new TypeError('Failed to fetch');
    });
    const e2 = (await down.health().catch((x: unknown) => x)) as ApiError;
    expect([e2.status, e2.type]).toEqual([0, 'network_error']);
    expect(parseErrorBody(500, '{"error":{"type":"internal_error","message":"Internal server error"}}')).toEqual({ type: 'internal_error', message: 'Internal server error', details: undefined });
  });

  it('aborts propagate as AbortError (not ApiError)', async () => {
    const { client } = make();
    const ac = new AbortController();
    ac.abort();
    const e = await client.meta({ signal: ac.signal }).catch((x: unknown) => x);
    expect((e as Error).name).toBe('AbortError');
    expect(e).not.toBeInstanceOf(ApiError);
  });

  it('export returns the blob and the Content-Disposition filename', async () => {
    const { client, calls } = make({
      'POST /api/v1/export/csv': () => new Response('a,b\n1,2\n', { status: 200, headers: { 'content-type': 'text/csv', 'content-disposition': 'attachment; filename="summary.csv"' } }),
      'POST /api/v1/export/nope': () => toResponse(F.error404),
    });
    const f = await client.export('csv', {} as never, { csvTable: 'summary' });
    expect(f.filename).toBe('summary.csv');
    expect(await f.blob.text()).toBe('a,b\n1,2\n');
    expect(calls[0]!.url).toBe('/api/v1/export/csv?csv_table=summary');
    await expect(client.export('nope', {} as never)).rejects.toBeInstanceOf(ApiError);
  });

  it('stripNull keeps falsy non-null values', () => {
    expect(stripNull({ a: null, b: undefined, c: 0, d: false, e: '' })).toEqual({ c: 0, d: false, e: '' });
  });
});
