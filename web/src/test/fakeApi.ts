/**
 * A fake `fetch` that serves the recorded real API responses. Routes match on
 * method + path; a route can be overridden per test (e.g. to inject an error).
 */
import { F, clone, type Recorded } from './fixtures';
import type { FetchLike } from '../api/client';

export interface Call {
  method: string;
  path: string;
  url: string;
  body: unknown;
  signal?: AbortSignal | null;
}

type Handler = (body: unknown, call: Call) => Recorded<unknown> | Promise<Recorded<unknown>> | Response;

const SAMPLE_FIXTURES: Record<string, Recorded<unknown>> = {
  'graphs/mini_sparse_moe': F.sampleGraph,
  'hardware/cluster_b300_single_node': F.sampleHardware,
  'hardware/cluster_multinode_roce': F.sampleHardwareMulti,
  'deployments/pd_dep4_megamoe': F.sampleDeployment,
  'workloads/sweep_prefill_decode': F.sampleWorkload,
};

export function defaultRoutes(): Record<string, Handler> {
  const r: Record<string, Handler> = {
    'GET /api/v1/health': () => F.health,
    'GET /api/v1/meta': () => F.meta,
    'GET /api/v1/samples': () => F.samples,
    // Sample documents are valid (recorded `validate_ok`, re-labelled with the requested kind);
    // an empty-roles deployment reproduces the recorded invalid response.
    'POST /api/v1/validate': (b) => {
      const { kind, document } = b as { kind?: string; document?: { roles?: object } };
      if (kind === 'deployment' && document?.roles && !Object.keys(document.roles).length) return F.validateInvalid;
      return { ...F.validateOk, body: { ...F.validateOk.body, kind: kind ?? F.validateOk.body.kind } };
    },
    'POST /api/v1/hardware/routes': () => F.routes,
    'POST /api/v1/graph/lower': () => F.lowerDecode,
    'POST /api/v1/graph/patch/fuse': () => F.fuse,
    'POST /api/v1/graph/patch/unfuse': () => F.unfuse,
    // Replays the recorded apply responses: an unfuse-only patch needs the deployment (preset).
    'POST /api/v1/graph/patch/apply': (b) => {
      const { graph_patch, deployment } = b as { graph_patch?: { unfuse?: string[] }; deployment?: unknown };
      if (!(graph_patch?.unfuse ?? []).length) return F.apply;
      return deployment ? F.applyUnfusePreset : F.applyDeploymentRequired;
    },
    'POST /api/v1/graph/expand': () => F.expand,
    'POST /api/v1/simulate': () => F.simulate,
    'POST /api/v1/sweep': () => F.sweep,
  };
  for (const [k, v] of Object.entries(SAMPLE_FIXTURES)) r[`GET /api/v1/samples/${k}`] = () => v;
  return r;
}

export function toResponse(rec: Recorded<unknown>, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(clone(rec.body)), { status: rec.status, headers: { 'content-type': 'application/json', ...headers } });
}

export function fakeFetch(overrides: Record<string, Handler> = {}) {
  const routes = { ...defaultRoutes(), ...overrides };
  const calls: Call[] = [];
  const fetchImpl: FetchLike = async (input, init) => {
    const method = init?.method ?? 'GET';
    const path = input.split('?')[0]!;
    const body = typeof init?.body === 'string' ? JSON.parse(init.body) : undefined;
    const call = { method, path, url: input, body, signal: init?.signal };
    calls.push(call);
    if (init?.signal?.aborted) throw new DOMException('Aborted', 'AbortError');
    const h = routes[`${method} ${path}`];
    if (!h) return toResponse({ request: { method, path }, status: 404, body: { error: { type: 'not_found', message: `${path} not found` } } });
    const out = await h(body, call);
    if (init?.signal?.aborted) throw new DOMException('Aborted', 'AbortError');
    return out instanceof Response ? out : toResponse(out);
  };
  return { fetchImpl, calls };
}
