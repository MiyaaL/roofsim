/**
 * The Studio's single store (zustand). It owns the five documents (with
 * undo/redo), API-derived views and UI state. Document edits are the pure
 * functions of `src/model`; everything numeric (validation, routes, lowering,
 * fusion, simulation) is requested from the API through {@link RoofSimClient}.
 *
 * Every API failure goes through `reportError` → toast list; nothing is swallowed.
 * Aborted requests (superseded or cancelled) are not errors.
 */
import { createStore, type StoreApi } from 'zustand/vanilla';
import { ApiError, isAbortError, RoofSimClient } from '../api/client';
import type {
  CostMode,
  Meta,
  RoutesResult,
  SamplesListing,
  SimulateRequest,
  SimulateResult,
  SweepResult,
  ValidateResult,
} from '../api/types';
import { DOC_KINDS, EMPTY_DOCUMENTS, SAMPLE_KIND, VALIDATE_KIND, type DocKind, type Documents, type GraphDoc } from '../model/types';
import * as H from '../model/history';
import { normalisePatch, isPatchEmpty } from '../model/patch';
import { roleBindingsMap, roleNames } from '../model/deployment';
import { structureKey } from '../model/graph';
import { browserDownload, jsonBlob, type Downloader } from './download';

export type Theme = 'light' | 'dark';
export type Tab = 'cluster' | 'graph' | 'inspector';
export type GraphView = 'source' | 'lowered';
export type Selection1 = { type: 'node' | 'link'; id: string } | { type: 'node_profile' | 'chip_profile'; id: string } | null;

export interface Toast {
  id: number;
  title: string;
  message: string;
  type: string;
  status: number;
  details?: unknown;
}

export interface Async<T> {
  status: 'idle' | 'loading' | 'ok' | 'error';
  data: T | null;
  error: string | null;
  /** Input key the data was computed for (stale when it differs from the current one). */
  key: string | null;
}

const idle = <T>(): Async<T> => ({ status: 'idle', data: null, error: null, key: null });

export interface SimulationState extends Async<SimulateResult | SweepResult> {
  kind: 'simulate' | 'sweep' | null;
  /** Index into `summary` / `records` the canvases colour by. */
  rowIndex: number;
  request: SimulateRequest | null;
}

export interface StudioState {
  history: H.History<Documents>;
  meta: Meta | null;
  samples: SamplesListing | null;
  bootstrap: Async<true>;
  theme: Theme;
  tab: Tab;
  costMode: CostMode;
  scenario: string | null;
  role: string | null;
  sel1: Selection1;
  sel2: string[];
  /** Supernodes expanded to show their members on Canvas 2. */
  expanded: ReadonlySet<string>;
  graphView: GraphView;
  validation: Partial<Record<DocKind, ValidateResult>> & { status?: 'idle' | 'loading' | 'done' };
  routes: Async<RoutesResult>;
  lowered: Async<GraphDoc>;
  /** API patch previews: `previewKey(...)` → fused graph (source graph + graph_patch + preset). */
  fused: Record<string, GraphDoc>;
  preview: { status: 'idle' | 'loading' | 'error'; error: string | null; key: string | null };
  fuseBusy: boolean;
  simulation: SimulationState;
  toasts: Toast[];
}

export interface StudioActions {
  docs(): Documents;
  edit<K extends DocKind>(kind: K, fn: (doc: NonNullable<Documents[K]>) => Documents[K], coalesceKey?: string): void;
  setDocument<K extends DocKind>(kind: K, doc: Documents[K], opts?: { resetHistory?: boolean }): void;
  undo(): void;
  redo(): void;
  sealHistory(): void;
  init(): Promise<void>;
  loadSample(kind: DocKind, name: string): Promise<void>;
  loadDefaultSamples(): Promise<void>;
  importDocument(kind: DocKind, text: string): void;
  exportDocument(kind: DocKind): void;
  validateAll(): Promise<void>;
  refreshRoutes(force?: boolean): Promise<void>;
  refreshLowered(): Promise<void>;
  refreshPreview(): Promise<void>;
  fuse(group: { group_id: string; member_node_ids: string[]; fusion_kind?: string; comm_sm_fraction?: number }): Promise<boolean>;
  unfuse(groupId: string): Promise<boolean>;
  simulationRequest(): SimulateRequest | null;
  runSimulation(): Promise<void>;
  runSweep(params: Record<string, (number | boolean | string)[]>): Promise<void>;
  cancelSimulation(): void;
  exportResults(fmt: string, csvTable?: 'ops' | 'summary'): Promise<void>;
  setTheme(t: Theme): void;
  setTab(t: Tab): void;
  setCostMode(m: CostMode): void;
  setScenario(s: string | null): void;
  setRole(r: string | null): void;
  select1(s: Selection1): void;
  select2(ids: string[]): void;
  toggleExpanded(id: string): void;
  setGraphView(v: GraphView): void;
  setRowIndex(i: number): void;
  reportError(title: string, e: unknown): void;
  dismissToast(id: number): void;
}

export type Studio = StudioState & StudioActions;
export type StudioStore = StoreApi<Studio>;

export interface StudioDeps {
  client?: RoofSimClient;
  download?: Downloader;
  /** Debounce for auto-refreshed derived views (routes / lowered graph). */
  debounceMs?: number;
}

/**
 * The deployment is sent to fuse/unfuse/apply only when the API needs its preset
 * to resolve `unfuse` entries (preset supernodes); otherwise the Source view shows
 * just the graph_patch groups and preset fusions appear in the Lowered view.
 * Without a deployment such a request fails with the API's `deployment_required` 400.
 */
export function needsPreset(patchAfter: { unfuse?: string[] } | null | undefined): boolean {
  return (patchAfter?.unfuse ?? []).length > 0;
}

/** Key of a fused-graph preview: graph structure + patch + preset. */
export function previewKey(d: Documents): string | null {
  if (!d.graph) return null;
  return `${structureKey(d.graph)}#${JSON.stringify(normalisePatch(d.graph_patch))}#${d.deployment?.fusions?.preset ?? ''}`;
}

export function loweredKey(d: Documents, role: string | null): string | null {
  if (!d.graph || !d.deployment) return null;
  return [structureKey(d.graph), JSON.stringify(d.graph_patch ?? null), JSON.stringify(d.deployment), JSON.stringify(d.hardware ?? null), role ?? ''].join('#');
}

export function routesKey(d: Documents): string | null {
  if (!d.hardware || !d.deployment) return null;
  return JSON.stringify([d.hardware.cluster_nodes, d.hardware.cluster_links, d.hardware.node_profiles, d.hardware.chip_profiles, roleBindingsMap(d.deployment)]);
}

function describeError(e: unknown): Omit<Toast, 'id' | 'title'> {
  if (e instanceof ApiError) return { message: e.message, type: e.type, status: e.status, details: e.details };
  return { message: e instanceof Error ? e.message : String(e), type: 'client_error', status: 0 };
}

const DEFAULT_SAMPLES: Partial<Record<DocKind, string>> = {
  graph: 'mini_sparse_moe',
  hardware: 'cluster_b300_single_node',
  deployment: 'pd_dep4_megamoe',
  workload: 'sweep_prefill_decode',
};

export function createStudioStore(deps: StudioDeps = {}): StudioStore {
  const client = deps.client ?? new RoofSimClient();
  const download = deps.download ?? browserDownload;
  const debounceMs = deps.debounceMs ?? 350;
  let toastSeq = 0;
  let simAbort: AbortController | null = null;
  let routesAbort: AbortController | null = null;
  let lowerAbort: AbortController | null = null;

  return createStore<Studio>()((set, get) => {
    const docs = () => get().history.present;

    const fixPickers = () => {
      const d = docs();
      const roles = roleNames(d.deployment);
      const scen = (d.workload?.scenarios ?? []).map((s) => s.name);
      const { role, scenario } = get();
      set({
        role: role && roles.includes(role) ? role : (roles.includes('decode') ? 'decode' : roles[0] ?? null),
        scenario: scenario && scen.includes(scenario) ? scenario : null,
      });
    };

    const reportError = (title: string, e: unknown) => {
      if (isAbortError(e)) return;
      const t: Toast = { id: ++toastSeq, title, ...describeError(e) };
      set((s) => ({ toasts: [...s.toasts.slice(-4), t] }));
    };

    let routesTimer: ReturnType<typeof setTimeout> | null = null;
    let lowerTimer: ReturnType<typeof setTimeout> | null = null;
    let previewTimer: ReturnType<typeof setTimeout> | null = null;
    const schedule = () => {
      // Derived views follow document edits, debounced so typing never floods the API.
      if (get().routes.key !== null || get().routes.status !== 'idle') {
        if (routesTimer) clearTimeout(routesTimer);
        routesTimer = setTimeout(() => void get().refreshRoutes(), debounceMs);
      }
      if (get().graphView === 'lowered') {
        if (lowerTimer) clearTimeout(lowerTimer);
        lowerTimer = setTimeout(() => void get().refreshLowered(), debounceMs);
      }
      const d = docs();
      if (!isPatchEmpty(d.graph_patch) && !get().fused[previewKey(d) ?? '']) {
        if (previewTimer) clearTimeout(previewTimer);
        previewTimer = setTimeout(() => void get().refreshPreview(), debounceMs);
      }
    };

    return {
      history: H.createHistory<Documents>(EMPTY_DOCUMENTS),
      meta: null,
      samples: null,
      bootstrap: idle(),
      theme: 'light',
      tab: 'cluster',
      costMode: 'roofline_ideal',
      scenario: null,
      role: null,
      sel1: null,
      sel2: [],
      expanded: new Set<string>(),
      graphView: 'source',
      validation: {},
      routes: idle(),
      lowered: idle(),
      fused: {},
      preview: { status: 'idle', error: null, key: null },
      fuseBusy: false,
      simulation: { ...idle(), kind: null, rowIndex: 0, request: null },
      toasts: [],

      docs,

      edit(kind, fn, coalesceKey) {
        const d = docs();
        const cur = d[kind];
        if (cur === null) return;
        const next = fn(cur as NonNullable<Documents[typeof kind]>);
        if (Object.is(next, cur)) return;
        set((s) => ({ history: H.commit(s.history, { ...d, [kind]: next }, coalesceKey ?? null) }));
        fixPickers();
        schedule();
      },

      setDocument(kind, doc, opts) {
        const d = { ...docs(), [kind]: doc };
        set((s) => ({ history: opts?.resetHistory ? H.reset(d) : H.commit(s.history, d) }));
        fixPickers();
        schedule();
      },

      undo() {
        set((s) => ({ history: H.undo(s.history) }));
        fixPickers();
        schedule();
      },
      redo() {
        set((s) => ({ history: H.redo(s.history) }));
        fixPickers();
        schedule();
      },
      sealHistory() {
        set((s) => ({ history: H.seal(s.history) }));
      },

      async init() {
        set({ bootstrap: { ...idle(), status: 'loading' } });
        try {
          const [meta, samples] = await Promise.all([client.meta(), client.samples()]);
          set({ meta, samples, bootstrap: { status: 'ok', data: true, error: null, key: null } });
        } catch (e) {
          set({ bootstrap: { status: 'error', data: null, error: describeError(e).message, key: null } });
          reportError('Cannot load API metadata', e);
        }
      },

      async loadSample(kind, name) {
        const sk = SAMPLE_KIND[kind];
        if (!sk) return;
        try {
          const doc = await client.sample<Documents[typeof kind]>(sk, name);
          // Drop graph-derived caches first so setDocument re-schedules the patch preview.
          if (kind === 'graph') set({ sel2: [], fused: {}, lowered: idle() });
          get().setDocument(kind, doc);
          if (kind === 'hardware') set({ sel1: null });
        } catch (e) {
          reportError(`Cannot load sample ${sk}/${name}`, e);
        }
      },

      async loadDefaultSamples() {
        const kinds = Object.keys(DEFAULT_SAMPLES) as DocKind[];
        try {
          const loaded = await Promise.all(kinds.map((k) => client.sample(SAMPLE_KIND[k]!, DEFAULT_SAMPLES[k]!)));
          const d: Documents = { ...EMPTY_DOCUMENTS };
          kinds.forEach((k, i) => ((d as unknown as Record<string, unknown>)[k] = loaded[i]));
          set({ history: H.reset(d), sel1: null, sel2: [], fused: {}, lowered: idle(), routes: idle(), validation: {}, simulation: { ...idle(), kind: null, rowIndex: 0, request: null } });
          fixPickers();
        } catch (e) {
          reportError('Cannot load default samples', e);
        }
      },

      importDocument(kind, text) {
        let doc: unknown;
        try {
          doc = JSON.parse(text);
        } catch (e) {
          reportError(`Import ${kind}: not valid JSON`, e);
          return;
        }
        if (!doc || typeof doc !== 'object' || Array.isArray(doc)) {
          reportError(`Import ${kind}`, new Error('expected a JSON object'));
          return;
        }
        if (kind === 'graph') set({ sel2: [], fused: {} });
        get().setDocument(kind, doc as Documents[typeof kind]);
      },

      exportDocument(kind) {
        const doc = docs()[kind];
        if (!doc) return;
        const idField = { graph: 'graph_id', hardware: 'cluster_id', deployment: 'deployment_id', workload: 'workload_id', graph_patch: '' }[kind];
        const base = (idField && typeof (doc as Record<string, unknown>)[idField] === 'string' ? (doc as Record<string, string>)[idField] : kind) || kind;
        download(jsonBlob(doc), kind === 'graph_patch' ? 'graph_patch.json' : `${base}.${kind === 'graph' ? 'simgraph' : kind}.json`);
      },

      async validateAll() {
        const d = docs();
        set({ validation: { status: 'loading' } });
        const out: StudioState['validation'] = {};
        await Promise.all(
          DOC_KINDS.map(async (k) => {
            const kind = VALIDATE_KIND[k];
            const doc = d[k];
            if (!kind || !doc) return;
            try {
              out[k] = await client.validate(doc, kind);
            } catch (e) {
              reportError(`Validate ${k}`, e);
            }
          }),
        );
        set({ validation: { ...out, status: 'done' } });
      },

      async refreshRoutes(force = false) {
        const d = docs();
        const key = routesKey(d);
        const cur = get().routes;
        if (!force && key !== null && cur.key === key && cur.status !== 'idle') return;
        if (!key || !d.hardware || !d.deployment) {
          set({ routes: idle() });
          return;
        }
        const role_bindings = roleBindingsMap(d.deployment);
        if (!Object.keys(role_bindings).length) {
          set({ routes: { status: 'error', data: null, error: 'No role has node_bindings', key } });
          return;
        }
        routesAbort?.abort();
        const ac = (routesAbort = new AbortController());
        set((s) => ({ routes: { ...s.routes, status: 'loading', key } }));
        try {
          const data = await client.routes({ hardware: d.hardware, role_bindings }, { signal: ac.signal });
          set({ routes: { status: 'ok', data, error: null, key } });
        } catch (e) {
          if (isAbortError(e)) return;
          // Routes errors are shown inline in the role panel (expected while editing bindings).
          set({ routes: { status: 'error', data: null, error: describeError(e).message, key } });
        }
      },

      async refreshLowered() {
        const d = docs();
        const role = get().role;
        const key = loweredKey(d, role);
        if (!key || !d.graph || !d.deployment) return;
        if (get().lowered.key === key && get().lowered.status === 'ok') return;
        lowerAbort?.abort();
        const ac = (lowerAbort = new AbortController());
        set((s) => ({ lowered: { ...s.lowered, status: 'loading', key } }));
        try {
          const res = await client.lower(
            { graph: d.graph, deployment: d.deployment, role, graph_patch: isPatchEmpty(d.graph_patch) ? null : d.graph_patch, hardware: d.hardware },
            { signal: ac.signal },
          );
          set({ lowered: { status: 'ok', data: res.graph, error: null, key } });
        } catch (e) {
          if (isAbortError(e)) return;
          set({ lowered: { status: 'error', data: null, error: describeError(e).message, key } });
          reportError('Lower graph', e);
        }
      },

      async refreshPreview() {
        const d = docs();
        const key = previewKey(d);
        if (!key || !d.graph || isPatchEmpty(d.graph_patch) || get().fused[key]) return;
        if (get().preview.key === key && get().preview.status !== 'idle') return;
        const patch = normalisePatch(d.graph_patch);
        set({ preview: { status: 'loading', error: null, key } });
        try {
          const res = await client.apply({
            graph: d.graph,
            graph_patch: patch,
            deployment: needsPreset(patch) ? d.deployment : null,
          });
          set((s) => ({ fused: { ...s.fused, [key]: res.graph }, preview: { status: 'idle', error: null, key } }));
        } catch (e) {
          set({ preview: { status: 'error', error: describeError(e).message, key } });
          reportError('graph_patch preview', e);
        }
      },

      async fuse(group) {
        const d = docs();
        if (!d.graph) return false;
        set({ fuseBusy: true });
        try {
          const res = await client.fuse({
            graph: d.graph,
            graph_patch: d.graph_patch,
            group,
            deployment: needsPreset(d.graph_patch) ? d.deployment : null,
          });
          const next = { ...d, graph_patch: res.graph_patch };
          const k = previewKey(next)!;
          set((s) => ({ fused: { ...s.fused, [k]: res.graph }, sel2: [group.group_id] }));
          get().setDocument('graph_patch', res.graph_patch);
          return true;
        } catch (e) {
          reportError('Fuse failed', e);
          return false;
        } finally {
          set({ fuseBusy: false });
        }
      },

      async unfuse(groupId) {
        const d = docs();
        if (!d.graph) return false;
        set({ fuseBusy: true });
        try {
          const patch = normalisePatch(d.graph_patch);
          const isPatchGroup = patch.fusion_groups.some((g) => g.group_id === groupId);
          const res = await client.unfuse({
            graph: d.graph,
            graph_patch: d.graph_patch,
            group_id: groupId,
            deployment: !isPatchGroup || needsPreset(patch) ? d.deployment : null,
          });
          const next = { ...d, graph_patch: res.graph_patch };
          set((s) => ({ fused: { ...s.fused, [previewKey(next)!]: res.graph }, sel2: [] }));
          get().setDocument('graph_patch', res.graph_patch);
          return true;
        } catch (e) {
          reportError('Unfuse failed', e);
          return false;
        } finally {
          set({ fuseBusy: false });
        }
      },

      simulationRequest() {
        const d = docs();
        if (!d.graph || !d.hardware || !d.deployment || !d.workload) return null;
        const { scenario, costMode } = get();
        return {
          graph: d.graph,
          hardware: d.hardware,
          deployment: d.deployment,
          workload: d.workload,
          scenario,
          mode: costMode,
          graph_patch: isPatchEmpty(d.graph_patch) ? null : d.graph_patch,
        };
      },

      async runSimulation() {
        await runSim('simulate', {});
      },

      async runSweep(params) {
        await runSim('sweep', params);
      },

      cancelSimulation() {
        simAbort?.abort();
        simAbort = null;
        set((s) => ({ simulation: { ...s.simulation, status: s.simulation.data ? 'ok' : 'idle' } }));
      },

      async exportResults(fmt, csvTable) {
        const sim = get().simulation;
        const req = sim.request ?? get().simulationRequest();
        if (!req) return;
        try {
          const file = await client.export(fmt, req, { csvTable });
          download(file.blob, file.filename);
        } catch (e) {
          reportError(`Export ${fmt}`, e);
        }
      },

      setTheme: (theme) => set({ theme }),
      setTab: (tab) => set({ tab }),
      setCostMode: (costMode) => set({ costMode }),
      setScenario: (scenario) => set({ scenario }),
      setRole(role) {
        // Issue #55: the canvas shows the step of the selected role, so follow the role with the
        // results row too (same choice as after a run) — else Lowered (prefill) would be costed
        // with the decode row and vice versa.
        const sim = get().simulation;
        const res = sim.data;
        const cur = res?.summary[sim.rowIndex];
        const next = res && role && cur?.role !== role ? res.summary.findIndex((r) => r.status === 'ok' && r.role === role) : -1;
        set(next >= 0 ? { role, simulation: { ...sim, rowIndex: next } } : { role });
        if (get().graphView === 'lowered') void get().refreshLowered();
      },
      select1: (sel1) => set({ sel1 }),
      select2: (sel2) => set({ sel2 }),
      toggleExpanded: (id) =>
        set((s) => {
          const next = new Set(s.expanded);
          if (next.has(id)) next.delete(id);
          else next.add(id);
          return { expanded: next };
        }),
      setGraphView(graphView) {
        set({ graphView });
        if (graphView === 'lowered') void get().refreshLowered();
      },
      setRowIndex: (rowIndex) => set((s) => ({ simulation: { ...s.simulation, rowIndex } })),
      reportError,
      dismissToast: (id) => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),
    };

    async function runSim(kind: 'simulate' | 'sweep', params: Record<string, (number | boolean | string)[]>) {
      const req = get().simulationRequest();
      if (!req) {
        reportError('Run', new Error('Load a graph, hardware, deployment and workload first'));
        return;
      }
      simAbort?.abort();
      const ac = (simAbort = new AbortController());
      const body = kind === 'sweep' ? { ...req, params } : req;
      set((s) => ({ simulation: { ...s.simulation, status: 'loading', error: null } }));
      try {
        const data = kind === 'sweep' ? await client.sweep({ ...req, params }, { signal: ac.signal }) : await client.simulate(req, { signal: ac.signal });
        const role = get().role;
        const preferred = data.summary.findIndex((r) => r.status === 'ok' && (!role || r.role === role));
        const first = preferred >= 0 ? preferred : Math.max(0, data.summary.findIndex((r) => r.status === 'ok'));
        set({ simulation: { status: 'ok', data, error: null, key: null, kind, rowIndex: first, request: body } });
      } catch (e) {
        if (isAbortError(e)) return;
        set((s) => ({ simulation: { ...s.simulation, status: 'error', error: describeError(e).message } }));
        reportError(kind === 'sweep' ? 'Sweep failed' : 'Simulation failed', e);
      } finally {
        if (simAbort === ac) simAbort = null;
      }
    }
  });
}
