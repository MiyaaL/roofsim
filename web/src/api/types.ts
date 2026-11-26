/**
 * Hand-written types for `/api/v1` (see docs/API.md, src/roofsim/api/app.py).
 * Pinned to recorded real responses in `src/api/__fixtures__` by
 * `client.test.ts`, so a drift in the API shape fails the web test suite.
 */
import type {
  DeploymentDoc,
  FusionGroupSpec,
  GraphDoc,
  GraphPatchDoc,
  HardwareDoc,
  WorkloadDoc,
} from '../model/types';

export type CostMode = 'roofline_ideal' | 'calibrated';
export type BoundType = 'compute' | 'hbm' | 'comm' | 'launch';
export const BOUND_TYPES: readonly BoundType[] = ['compute', 'hbm', 'comm', 'launch'];

export interface ApiErrorBody {
  type: string;
  message: string;
  details?: unknown;
}

export interface Health {
  status: string;
  version: string;
}

export interface Meta {
  version: string;
  fusion_presets: { name: string; description: string }[];
  fusion_kinds: string[];
  op_types: string[];
  collective_kinds: string[];
  parallel_axes: string[];
  dtypes: string[];
  export_formats: string[];
  cost_modes: string[];
  sweep_scenario_fields: string[];
  max_sweep_points: number;
  document_kinds: string[];
}

export interface SampleEntry {
  name: string;
  file: string;
}

export interface SamplesListing {
  samples: Record<string, SampleEntry[]>;
}

export interface ValidateResult {
  kind: string;
  valid: boolean;
  errors: string[];
}

export interface RankPlacement {
  global_rank: number;
  node_id: string;
  local_gpu_id: number;
  chip_name: string;
  node_profile_name: string;
  [k: string]: unknown;
}

export interface Route {
  is_intra_node: boolean;
  fabric_type: string;
  effective_bw_gbps: number;
  latency_us: number;
  hops: number;
  topology_kind?: string;
  oversubscription?: number;
  [k: string]: unknown;
}

export interface RoleRoutes {
  bindings: string[];
  n_ranks: number;
  placements: RankPlacement[];
  collective_route: Route;
  hourly_cost_cny: number | null;
}

export interface RoutesResult {
  cluster_id: string;
  roles: Record<string, RoleRoutes>;
  p2d_routes: { src_role: string; dst_role: string; route: Route }[];
}

export interface RoutesRequest {
  hardware: HardwareDoc;
  role_bindings: Record<string, string[]>;
  fabric_override?: string;
  p2d_pairs?: [string, string][];
}

export interface GraphResult {
  graph: GraphDoc;
}

export interface PatchResult {
  graph_patch: GraphPatchDoc;
  graph: GraphDoc;
}

export interface LowerRequest {
  graph: GraphDoc;
  deployment: DeploymentDoc;
  role?: string | null;
  bindings?: Record<string, number>;
  graph_patch?: GraphPatchDoc | null;
  hardware?: HardwareDoc | null;
}

export interface FuseRequest {
  graph: GraphDoc;
  graph_patch?: GraphPatchDoc | null;
  group: FusionGroupSpec;
  deployment?: DeploymentDoc | null;
}

export interface UnfuseRequest {
  graph: GraphDoc;
  graph_patch?: GraphPatchDoc | null;
  group_id: string;
  deployment?: DeploymentDoc | null;
}

/** `POST /graph/patch/apply`: the patch (+ deployment preset) applied to `graph`. */
export interface ApplyRequest {
  graph: GraphDoc;
  graph_patch?: GraphPatchDoc | null;
  deployment?: DeploymentDoc | null;
}

export interface SimulateRequest {
  graph: GraphDoc;
  hardware: HardwareDoc;
  deployment: DeploymentDoc;
  workload: WorkloadDoc;
  scenario?: string | null;
  role?: string | null;
  mode?: CostMode | null;
  bindings?: Record<string, number> | null;
  graph_patch?: GraphPatchDoc | null;
}

export type SweepValue = number | boolean | string;

export interface SweepRequest extends SimulateRequest {
  params: Record<string, SweepValue[]>;
  max_points?: number;
}

/** One row of `summary` (= `roofsim.exporters.result_to_rows`). */
export interface SummaryRow {
  point_index: number | null;
  scenario: string;
  role: string | null;
  phase: string;
  status: 'ok' | 'error' | string;
  error: string | null;
  mode: string | null;
  chip?: string | null;
  evaluation?: string | null;
  step_ms: number | null;
  dominant_bottleneck: BoundType | string | null;
  compute_bound_ms?: number | null;
  hbm_bound_ms?: number | null;
  comm_bound_ms?: number | null;
  launch_bound_ms?: number | null;
  hbm_peak_gb: number | null;
  hbm_capacity_gb: number | null;
  oom: boolean | null;
  ttft_ms: number | null;
  tpot_ms: number | null;
  tokens_per_s: number | null;
  tokens_per_s_per_gpu?: number | null;
  n_gpus?: number | null;
  role_hourly_cost_cny?: number | null;
  cny_per_m_tokens: number | null;
  slo_pass: boolean | null;
  n_ops?: number | null;
  [k: string]: unknown;
}

/** One row of `ops` (= `roofsim.exporters.op_rows`). */
export interface OpRow {
  point_index: number | null;
  scenario: string;
  role: string | null;
  phase: string;
  node_id: string;
  name: string | null;
  op_type: string;
  layer_group_id: string | null;
  repeat: number;
  bound_type: BoundType | string;
  t_layer_ms: number;
  t_total_ms: number;
  t_compute_ms: number;
  t_hbm_ms: number;
  t_comm_ms: number;
  t_launch_ms: number;
  flops: number;
  arithmetic_intensity: number | null;
  achieved_tflops: number | null;
  effective_compute_dtype?: string | null;
  n_members: number;
  [k: string]: unknown;
}

export interface OpResult {
  node_id: string;
  bound_type: string;
  t_total_ms: number;
  members: OpResult[];
  [k: string]: unknown;
}

export interface SimulationRecord {
  scenario: string;
  role: string | null;
  phase: string;
  status: string;
  error: string | null;
  params: Record<string, unknown>;
  point_index: number | null;
  mode: string | null;
  /** `{}` for error records. */
  metrics: Record<string, unknown> | null;
  /** `{}` for error records (hence every field optional). */
  hardware: { chip?: string; hbm_bandwidth_tbps?: number; compute_pflops?: Record<string, number> } | null;
  result: { op_results: OpResult[]; oom: boolean; [k: string]: unknown } | null;
  [k: string]: unknown;
}

export interface SimulateResult {
  format: string;
  records: SimulationRecord[];
  summary: SummaryRow[];
  ops: OpRow[];
}

export interface SweepResult extends SimulateResult {
  n_points: number;
  n_ok: number;
  n_error: number;
}
