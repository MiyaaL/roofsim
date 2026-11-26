/**
 * Loose, forward-compatible typings of the v0.1 documents owned by the Studio.
 *
 * Every interface carries an index signature: unknown fields (incl.
 * `attributes`, `ui_layout` and anything a newer schema adds) are carried
 * through edits untouched. Edit functions never rebuild objects from a field
 * whitelist; they spread the original and override only what they change.
 */

export type Json = null | boolean | number | string | Json[] | { [k: string]: Json };
export type JsonObject = { [k: string]: unknown };

export interface UiLayout {
  x?: number;
  y?: number;
  collapsed?: boolean;
  [k: string]: unknown;
}

// --------------------------------------------------------------------------- //
// cluster_hardware                                                            //
// --------------------------------------------------------------------------- //
export type ClusterNodeKind = 'compute_node' | 'gateway' | 'kv_storage' | 'switch';
export const CLUSTER_NODE_KINDS: readonly ClusterNodeKind[] = ['compute_node', 'switch', 'gateway', 'kv_storage'];
export const FABRIC_TYPES = ['nvlink', 'ib', 'roce', 'pcie', 'ethernet', 'storage_fabric'] as const;
export type FabricType = (typeof FABRIC_TYPES)[number];

export interface ClusterNode {
  id: string;
  kind: ClusterNodeKind | string;
  profile?: string;
  count?: number;
  attributes?: JsonObject;
  ui_layout?: UiLayout;
  [k: string]: unknown;
}

export interface ClusterLink {
  id: string;
  src: string;
  dst: string;
  bidirectional?: boolean;
  fabric_type: FabricType | string;
  bandwidth_gbps: number;
  latency_us: number;
  oversubscription?: number;
  [k: string]: unknown;
}

export interface NodeProfile {
  chip?: string;
  gpus_per_node?: number;
  [k: string]: unknown;
}

export interface HardwareDoc {
  schema_version?: string;
  cluster_id?: string;
  chip_profiles?: Record<string, JsonObject>;
  node_profiles?: Record<string, NodeProfile>;
  cluster_nodes: ClusterNode[];
  cluster_links?: ClusterLink[];
  [k: string]: unknown;
}

// --------------------------------------------------------------------------- //
// deployment                                                                  //
// --------------------------------------------------------------------------- //
export const PARALLEL_AXES = ['tp', 'dp', 'ep', 'pp', 'cp'] as const;
export type ParallelAxis = (typeof PARALLEL_AXES)[number];

export interface RoleConfig {
  node_bindings?: string[];
  tp?: number;
  dp?: number;
  ep?: number;
  pp?: number;
  cp?: number;
  [k: string]: unknown;
}

export interface DeploymentDoc {
  schema_version?: string;
  deployment_id?: string;
  roles: Record<string, RoleConfig>;
  fusions?: { preset?: string; [k: string]: unknown };
  [k: string]: unknown;
}

// --------------------------------------------------------------------------- //
// workload                                                                    //
// --------------------------------------------------------------------------- //
export interface Scenario {
  name: string;
  phase?: string;
  [k: string]: unknown;
}

export interface WorkloadDoc {
  schema_version?: string;
  workload_id?: string;
  scenarios: Scenario[];
  [k: string]: unknown;
}

// --------------------------------------------------------------------------- //
// simgraph                                                                    //
// --------------------------------------------------------------------------- //
export interface TensorMeta {
  name: string;
  shape: (number | string)[];
  dtype: string;
  [k: string]: unknown;
}

export interface GraphNode {
  node_id: string;
  op_type: string;
  name?: string;
  layer_group_id?: string | null;
  inputs: TensorMeta[];
  weights?: TensorMeta[];
  outputs: TensorMeta[];
  compute_dtype?: string;
  attributes?: JsonObject;
  execution?: JsonObject;
  ui_layout?: UiLayout;
  [k: string]: unknown;
}

export interface GraphEdge {
  src: string;
  dst: string;
  edge_kind?: string;
  tensor_name?: string;
  [k: string]: unknown;
}

export interface LayerGroup {
  group_id: string;
  repeat: number;
  stage: string;
  display_name?: string;
  active_in_phases?: string[];
  ui_layout?: UiLayout;
  [k: string]: unknown;
}

export interface GraphDoc {
  schema_version?: string;
  graph_id: string;
  model_name?: string;
  source_frontend?: string;
  symbolic_dims?: Record<string, number | string>;
  layer_groups: LayerGroup[];
  nodes: GraphNode[];
  edges: GraphEdge[];
  [k: string]: unknown;
}

// --------------------------------------------------------------------------- //
// graph_patch                                                                 //
// --------------------------------------------------------------------------- //
export interface FusionGroupSpec {
  group_id: string;
  member_node_ids: string[];
  fusion_kind?: string;
  comm_sm_fraction?: number;
  [k: string]: unknown;
}

export interface GraphPatchDoc {
  schema_version: string;
  fusion_groups: FusionGroupSpec[];
  unfuse: string[];
  [k: string]: unknown;
}

// --------------------------------------------------------------------------- //
// Document set                                                                //
// --------------------------------------------------------------------------- //
export interface Documents {
  graph: GraphDoc | null;
  hardware: HardwareDoc | null;
  deployment: DeploymentDoc | null;
  workload: WorkloadDoc | null;
  graph_patch: GraphPatchDoc | null;
}

export type DocKind = keyof Documents;
export const DOC_KINDS: readonly DocKind[] = ['graph', 'hardware', 'deployment', 'workload', 'graph_patch'];

/** API `/validate` kind for each Studio document (graph_patch is validated by the fuse/simulate endpoints). */
export const VALIDATE_KIND: Record<DocKind, string | null> = {
  graph: 'simgraph',
  hardware: 'cluster_hardware',
  deployment: 'deployment',
  workload: 'workload',
  graph_patch: null,
};

/** `/samples` listing key for each sample-backed document kind. */
export const SAMPLE_KIND: Partial<Record<DocKind, string>> = {
  graph: 'graphs',
  hardware: 'hardware',
  deployment: 'deployments',
  workload: 'workloads',
};

export const EMPTY_DOCUMENTS: Documents = {
  graph: null,
  hardware: null,
  deployment: null,
  workload: null,
  graph_patch: null,
};
