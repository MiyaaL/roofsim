/** Pure edit functions for the `cluster_hardware` document (Canvas 1). */
import type { ClusterLink, ClusterNode, ClusterNodeKind, HardwareDoc, JsonObject, UiLayout } from './types';
import { layeredLayout, type XY } from './layout';
import { deleteIn, setIn, uniqueId, type Path } from './util';

const ID_PREFIX: Record<string, string> = {
  compute_node: 'node',
  switch: 'switch',
  gateway: 'gw',
  kv_storage: 'kv',
};

const links = (hw: HardwareDoc): ClusterLink[] => hw.cluster_links ?? [];

export function findClusterNode(hw: HardwareDoc, id: string): ClusterNode | undefined {
  return hw.cluster_nodes.find((n) => n.id === id);
}

export function findLink(hw: HardwareDoc, id: string): ClusterLink | undefined {
  return links(hw).find((l) => l.id === id);
}

export interface NewClusterNode {
  kind: ClusterNodeKind;
  id?: string;
  profile?: string;
  position?: XY;
}

/** Append a node; compute nodes default to the first `node_profiles` entry. */
export function addClusterNode(hw: HardwareDoc, spec: NewClusterNode): HardwareDoc {
  const taken = hw.cluster_nodes.map((n) => n.id);
  const id = spec.id && !taken.includes(spec.id) ? spec.id : uniqueId(`${ID_PREFIX[spec.kind] ?? 'node'}-${hw.cluster_nodes.length}`, taken);
  const node: ClusterNode = { id, kind: spec.kind };
  if (spec.kind === 'compute_node') {
    const profile = spec.profile ?? Object.keys(hw.node_profiles ?? {})[0];
    if (profile) node.profile = profile;
    node.count = 1;
  }
  if (spec.position) node.ui_layout = { x: spec.position.x, y: spec.position.y };
  return { ...hw, cluster_nodes: [...hw.cluster_nodes, node] };
}

/** Remove a node and every link touching it. */
export function removeClusterNode(hw: HardwareDoc, id: string): HardwareDoc {
  if (!findClusterNode(hw, id)) return hw;
  const out: HardwareDoc = { ...hw, cluster_nodes: hw.cluster_nodes.filter((n) => n.id !== id) };
  if (hw.cluster_links) out.cluster_links = hw.cluster_links.filter((l) => l.src !== id && l.dst !== id);
  return out;
}

/** Persist a canvas position in `ui_layout` (other ui_layout keys are kept). */
export function moveClusterNode(hw: HardwareDoc, id: string, pos: XY): HardwareDoc {
  return {
    ...hw,
    cluster_nodes: hw.cluster_nodes.map((n) =>
      n.id === id ? { ...n, ui_layout: { ...(n.ui_layout ?? {}), x: pos.x, y: pos.y } as UiLayout } : n,
    ),
  };
}

/** Set a (possibly nested) field of a node. Renaming `id` rewires links. */
export function updateClusterNode(hw: HardwareDoc, id: string, path: Path, value: unknown): HardwareDoc {
  const idx = hw.cluster_nodes.findIndex((n) => n.id === id);
  if (idx < 0) return hw;
  if (path.length === 1 && path[0] === 'id') {
    const newId = String(value);
    if (!newId || newId === id || findClusterNode(hw, newId)) return hw;
    const out = setIn(hw, ['cluster_nodes', idx, 'id'], newId);
    if (!hw.cluster_links) return out;
    return {
      ...out,
      cluster_links: hw.cluster_links.map((l) =>
        l.src === id || l.dst === id ? { ...l, src: l.src === id ? newId : l.src, dst: l.dst === id ? newId : l.dst } : l,
      ),
    };
  }
  return value === undefined ? deleteIn(hw, ['cluster_nodes', idx, ...path]) : setIn(hw, ['cluster_nodes', idx, ...path], value);
}

function defaultFabric(a?: ClusterNode, b?: ClusterNode): string {
  const kinds = new Set([a?.kind, b?.kind]);
  if (kinds.has('kv_storage')) return 'storage_fabric';
  if (kinds.has('gateway')) return 'ethernet';
  return 'roce';
}

export interface NewLink {
  src: string;
  dst: string;
  id?: string;
  fabric_type?: string;
  bandwidth_gbps?: number;
  latency_us?: number;
  oversubscription?: number;
  bidirectional?: boolean;
}

/** Draw a link between two existing nodes (no-op when either end is missing). */
export function addLink(hw: HardwareDoc, spec: NewLink): HardwareDoc {
  const a = findClusterNode(hw, spec.src);
  const b = findClusterNode(hw, spec.dst);
  if (!a || !b) return hw;
  const taken = links(hw).map((l) => l.id);
  const id = spec.id && !taken.includes(spec.id) ? spec.id : uniqueId(`link-${spec.src}-${spec.dst}`, taken);
  const link: ClusterLink = {
    id,
    src: spec.src,
    dst: spec.dst,
    bidirectional: spec.bidirectional ?? true,
    fabric_type: spec.fabric_type ?? defaultFabric(a, b),
    bandwidth_gbps: spec.bandwidth_gbps ?? 400,
    latency_us: spec.latency_us ?? 5,
    oversubscription: spec.oversubscription ?? 1,
  };
  return { ...hw, cluster_links: [...links(hw), link] };
}

export function removeLink(hw: HardwareDoc, id: string): HardwareDoc {
  if (!findLink(hw, id)) return hw;
  return { ...hw, cluster_links: links(hw).filter((l) => l.id !== id) };
}

export function updateLink(hw: HardwareDoc, id: string, path: Path, value: unknown): HardwareDoc {
  const idx = links(hw).findIndex((l) => l.id === id);
  if (idx < 0) return hw;
  if (path.length === 1 && path[0] === 'id' && (!value || findLink(hw, String(value)))) return hw;
  return value === undefined ? deleteIn(hw, ['cluster_links', idx, ...path]) : setIn(hw, ['cluster_links', idx, ...path], value);
}

/** Edit a field of `node_profiles[name]` or `chip_profiles[name]`. */
export function updateProfile(
  hw: HardwareDoc,
  table: 'node_profiles' | 'chip_profiles',
  name: string,
  path: Path,
  value: unknown,
): HardwareDoc {
  if (!(hw[table] ?? {})[name]) return hw;
  return value === undefined ? deleteIn(hw, [table, name, ...path]) : setIn(hw, [table, name, ...path], value);
}

/** Add a profile by cloning an existing one (or `{}`), returning the new name too. */
export function addProfile(
  hw: HardwareDoc,
  table: 'node_profiles' | 'chip_profiles',
  base?: string,
): { hw: HardwareDoc; name: string } {
  const existing = (hw[table] ?? {}) as Record<string, JsonObject>;
  const name = uniqueId(base ? `${base}-copy` : table === 'node_profiles' ? 'node-profile' : 'chip', Object.keys(existing));
  const body = base && existing[base] ? structuredClone(existing[base]) : {};
  return { hw: { ...hw, [table]: { ...existing, [name]: body } }, name };
}

/** Positions for every cluster node: `ui_layout` when present, else deterministic auto-layout. */
export function clusterPositions(hw: HardwareDoc): Map<string, XY> {
  const ids = hw.cluster_nodes.map((n) => n.id);
  // Switches/gateways first so the auto layout puts fabric above compute.
  const auto = layeredLayout(
    ids,
    links(hw).map((l) => ({ src: l.src, dst: l.dst })),
    { rankGap: 140, nodeGap: 200, direction: 'TB', origin: { x: 40, y: 40 } },
  );
  const out = new Map<string, XY>();
  for (const n of hw.cluster_nodes) {
    const ui = n.ui_layout;
    if (ui && typeof ui.x === 'number' && typeof ui.y === 'number') out.set(n.id, { x: ui.x, y: ui.y });
    else out.set(n.id, auto.get(n.id)!);
  }
  return out;
}

/** Chip and GPU count of a compute node, resolved through `node_profiles`. */
export function computeNodeInfo(hw: HardwareDoc, node: ClusterNode): { chip?: string; gpus?: number } {
  const prof = node.profile ? (hw.node_profiles ?? {})[node.profile] : undefined;
  const gpus = typeof prof?.gpus_per_node === 'number' ? prof.gpus_per_node * (node.count ?? 1) : undefined;
  return { chip: typeof prof?.chip === 'string' ? prof.chip : undefined, gpus };
}
