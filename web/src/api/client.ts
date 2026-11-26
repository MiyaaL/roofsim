/**
 * Typed `/api/v1` client. This is the single place that understands the
 * `{"error": {type, message, details}}` contract: every non-2xx response (and
 * every network failure) becomes an {@link ApiError}, which the store surfaces
 * in the UI. Nothing here swallows an error.
 */
import type {
  ApiErrorBody,
  ApplyRequest,
  FuseRequest,
  GraphResult,
  Health,
  LowerRequest,
  Meta,
  PatchResult,
  RoutesRequest,
  RoutesResult,
  SamplesListing,
  SimulateRequest,
  SimulateResult,
  SweepRequest,
  SweepResult,
  UnfuseRequest,
  ValidateResult,
} from './types';
import type { GraphDoc } from '../model/types';

export const API_PREFIX = '/api/v1';

export class ApiError extends Error {
  readonly status: number;
  readonly type: string;
  readonly details: unknown;
  constructor(status: number, body: ApiErrorBody) {
    super(body.message);
    this.name = 'ApiError';
    this.status = status;
    this.type = body.type;
    this.details = body.details;
  }
}

export function isAbortError(e: unknown): boolean {
  return e instanceof DOMException ? e.name === 'AbortError' : (e as { name?: string } | null)?.name === 'AbortError';
}

/** Turn any failed response body into the error contract (tolerating non-JSON bodies). */
export function parseErrorBody(status: number, text: string): ApiErrorBody {
  try {
    const j = JSON.parse(text) as unknown;
    if (j && typeof j === 'object' && 'error' in j) {
      const e = (j as { error: unknown }).error;
      if (e && typeof e === 'object' && typeof (e as ApiErrorBody).message === 'string') {
        const eb = e as ApiErrorBody;
        return { type: typeof eb.type === 'string' ? eb.type : 'http_error', message: eb.message, details: eb.details };
      }
    }
  } catch {
    /* fall through: non-JSON body */
  }
  return { type: 'http_error', message: `HTTP ${status}${text ? `: ${text.slice(0, 200)}` : ''}` };
}

export type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

export interface CallOptions {
  signal?: AbortSignal;
}

export interface ExportFile {
  blob: Blob;
  filename: string;
}

export class RoofSimClient {
  private readonly base: string;
  private readonly fetchImpl: FetchLike;

  constructor(base = API_PREFIX, fetchImpl?: FetchLike) {
    this.base = base.replace(/\/$/, '');
    this.fetchImpl = fetchImpl ?? ((input, init) => globalThis.fetch(input, init));
  }

  private async raw(method: 'GET' | 'POST', path: string, body?: unknown, opts: CallOptions = {}): Promise<Response> {
    let res: Response;
    try {
      res = await this.fetchImpl(`${this.base}${path}`, {
        method,
        headers: body === undefined ? { accept: 'application/json' } : { 'content-type': 'application/json', accept: 'application/json' },
        body: body === undefined ? undefined : JSON.stringify(body),
        signal: opts.signal,
      });
    } catch (e) {
      if (isAbortError(e)) throw e;
      throw new ApiError(0, { type: 'network_error', message: `Cannot reach the RoofSim API (${(e as Error)?.message ?? e})` });
    }
    if (!res.ok) throw new ApiError(res.status, parseErrorBody(res.status, await res.text()));
    return res;
  }

  private async json<T>(method: 'GET' | 'POST', path: string, body?: unknown, opts?: CallOptions): Promise<T> {
    const res = await this.raw(method, path, body, opts);
    const text = await res.text();
    try {
      return JSON.parse(text) as T;
    } catch {
      throw new ApiError(res.status, { type: 'invalid_response', message: `Non-JSON response from ${path}` });
    }
  }

  health(o?: CallOptions) { return this.json<Health>('GET', '/health', undefined, o); }
  meta(o?: CallOptions) { return this.json<Meta>('GET', '/meta', undefined, o); }
  samples(o?: CallOptions) { return this.json<SamplesListing>('GET', '/samples', undefined, o); }
  sample<T = unknown>(kind: string, name: string, o?: CallOptions) {
    return this.json<T>('GET', `/samples/${encodeURIComponent(kind)}/${encodeURIComponent(name)}`, undefined, o);
  }
  validate(document: unknown, kind?: string, o?: CallOptions) {
    return this.json<ValidateResult>('POST', '/validate', kind ? { kind, document } : { document }, o);
  }
  routes(body: RoutesRequest, o?: CallOptions) { return this.json<RoutesResult>('POST', '/hardware/routes', body, o); }
  lower(body: LowerRequest, o?: CallOptions) { return this.json<GraphResult>('POST', '/graph/lower', stripNull(body), o); }
  fuse(body: FuseRequest, o?: CallOptions) { return this.json<PatchResult>('POST', '/graph/patch/fuse', stripNull(body), o); }
  unfuse(body: UnfuseRequest, o?: CallOptions) { return this.json<PatchResult>('POST', '/graph/patch/unfuse', stripNull(body), o); }
  apply(body: ApplyRequest, o?: CallOptions) { return this.json<GraphResult>('POST', '/graph/patch/apply', stripNull(body), o); }
  expand(graph: GraphDoc, o?: CallOptions) { return this.json<GraphResult>('POST', '/graph/expand', { graph }, o); }
  simulate(body: SimulateRequest, o?: CallOptions) { return this.json<SimulateResult>('POST', '/simulate', stripNull(body), o); }
  sweep(body: SweepRequest, o?: CallOptions) { return this.json<SweepResult>('POST', '/sweep', stripNull(body), o); }

  async export(fmt: string, body: SimulateRequest | SweepRequest, o?: CallOptions & { csvTable?: 'ops' | 'summary' }): Promise<ExportFile> {
    const q = fmt === 'csv' && o?.csvTable ? `?csv_table=${o.csvTable}` : '';
    const res = await this.raw('POST', `/export/${encodeURIComponent(fmt)}${q}`, stripNull(body), o);
    const cd = res.headers.get('content-disposition') ?? '';
    const m = /filename="?([^";]+)"?/i.exec(cd);
    return { blob: await res.blob(), filename: m?.[1] ?? `roofsim.${fmt}` };
  }
}

/** Drop top-level `null`/`undefined` optionals so pydantic defaults apply. */
export function stripNull<T extends object>(body: T): T {
  return Object.fromEntries(Object.entries(body).filter(([, v]) => v !== null && v !== undefined)) as T;
}
