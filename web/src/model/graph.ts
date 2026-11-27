/**
 * Pure helpers for the `simgraph` document (Canvas 2): the folded view model,
 * node moves / group collapse edits, and supernode introspection.
 *
 * Nothing here fuses, lowers or costs a graph — those results come from the API.
 */
import type { GraphDoc, GraphEdge, GraphNode, LayerGroup, UiLayout } from './types';
import { groupedLayout, type XY } from './layout';
import { isObject } from './util';

export const NODE_W = 190;
export const NODE_H = 56;
/** Padding of a group box around its members. */
export const GROUP_PAD = 28;
/** Height of a group box header (title, ×repeat badge, stage) above the padding. */
export const GROUP_HEADER = 30;

export interface ViewNode {
  id: string;
  node: GraphNode;
  /** Absolute canvas position. */
  position: XY;
  groupId: string | null;
}

export interface ViewGroup {
  id: string;
  group: LayerGroup;
  repeat: number;
  collapsed: boolean;
  memberIds: string[];
  /** Absolute top-left of the group box (the collapsed card keeps the same anchor). */
  position: XY;
  width: number;
  height: number;
}

export interface ViewEdge {
  id: string;
  source: string;
  target: string;
  label?: string;
  kind?: string;
}

export interface FoldedView {
  nodes: ViewNode[];
  groups: ViewGroup[];
  edges: ViewEdge[];
}

function hasXY(ui: UiLayout | undefined): ui is UiLayout & XY {
  return !!ui && typeof ui.x === 'number' && typeof ui.y === 'number';
}

export function findGraphNode(g: GraphDoc, id: string): GraphNode | undefined {
  return g.nodes.find((n) => n.node_id === id);
}

/** Group of every node (`null` = ungrouped or unknown group id). */
export function nodeGroups(g: GraphDoc): Map<string, string | null> {
  const known = new Set(g.layer_groups.map((lg) => lg.group_id));
  return new Map(g.nodes.map((n) => [n.node_id, n.layer_group_id && known.has(n.layer_group_id) ? n.layer_group_id : null]));
}

/**
 * Absolute position of every node: `ui_layout` when set, else a group-aware
 * auto-layout (each layer group is laid out as one block that leaves room for
 * the group box padding and header, so nodes never overlap foreign group boxes
 * and group boxes never overlap each other).
 */
export function graphPositions(g: GraphDoc): Map<string, XY> {
  return memo(posCache, g, () => {
    const ids = g.nodes.map((n) => n.node_id);
    const auto = groupedLayout(ids, g.edges, nodeGroups(g), {
      nodeW: NODE_W,
      nodeH: NODE_H,
      hGap: 40,
      vGap: 40,
      groupPadX: GROUP_PAD,
      groupTop: GROUP_PAD + GROUP_HEADER,
      groupBottom: GROUP_PAD,
      blockGap: 40,
      origin: { x: 60, y: 60 },
    });
    const out = new Map<string, XY>();
    for (const n of g.nodes) out.set(n.node_id, hasXY(n.ui_layout) ? { x: n.ui_layout.x, y: n.ui_layout.y } : auto.get(n.node_id)!);
    return out;
  });
}

const posCache = new WeakMap<GraphDoc, Map<string, XY>>();
const keyCache = new WeakMap<GraphDoc, string>();

function memo<V>(cache: WeakMap<GraphDoc, V>, g: GraphDoc, make: () => V): V {
  let v = cache.get(g);
  if (v === undefined) {
    v = make();
    cache.set(g, v);
  }
  return v;
}

/**
 * Structural identity of a graph: the whole document minus every `ui_layout`.
 * Moving or collapsing nodes does not change it, so API-derived views
 * (patch preview, lowered graph) are not refetched on layout edits.
 */
export function structureKey(g: GraphDoc): string {
  return memo(keyCache, g, () =>
    JSON.stringify(g, (k, v) => (k === 'ui_layout' ? undefined : v)),
  );
}

/**
 * Fold the graph by `layer_groups`: one container per group (with its
 * `repeat`), nodes positioned inside. A collapsed group (`ui_layout.collapsed`)
 * becomes a single card and edges into/out of its members are re-targeted to it.
 * Group collapse state is read from `layoutSource` (the editable document).
 */
export function foldedView(g: GraphDoc, pos: Map<string, XY> = graphPositions(g), layoutSource: GraphDoc = g): FoldedView {
  const groupOf = new Map<string, string | null>();
  const known = new Set(g.layer_groups.map((lg) => lg.group_id));
  const docGroups = new Map(layoutSource.layer_groups.map((lg) => [lg.group_id, lg]));
  for (const n of g.nodes) {
    const gid = n.layer_group_id ?? null;
    groupOf.set(n.node_id, gid && known.has(gid) ? gid : null);
  }
  const groups: ViewGroup[] = [];
  const collapsedIds = new Set<string>();
  for (const lg of g.layer_groups) {
    const memberIds = g.nodes.filter((n) => groupOf.get(n.node_id) === lg.group_id).map((n) => n.node_id);
    if (!memberIds.length) continue;
    const pts = memberIds.map((id) => pos.get(id) ?? { x: 0, y: 0 });
    const minX = Math.min(...pts.map((p) => p.x)) - GROUP_PAD;
    const minY = Math.min(...pts.map((p) => p.y)) - GROUP_PAD - GROUP_HEADER;
    const maxX = Math.max(...pts.map((p) => p.x)) + NODE_W + GROUP_PAD;
    const maxY = Math.max(...pts.map((p) => p.y)) + NODE_H + GROUP_PAD;
    const ui = docGroups.get(lg.group_id)?.ui_layout ?? lg.ui_layout;
    const collapsed = ui?.collapsed === true;
    if (collapsed) collapsedIds.add(lg.group_id);
    groups.push({
      id: lg.group_id,
      group: lg,
      repeat: typeof lg.repeat === 'number' ? lg.repeat : 1,
      collapsed,
      memberIds,
      position: { x: minX, y: minY },
      width: collapsed ? NODE_W + 40 : maxX - minX,
      height: collapsed ? NODE_H + 24 : maxY - minY,
    });
  }
  const visible = (id: string): string => {
    const gid = groupOf.get(id);
    return gid && collapsedIds.has(gid) ? `group:${gid}` : id;
  };
  const nodes: ViewNode[] = g.nodes
    .filter((n) => !collapsedIds.has(groupOf.get(n.node_id) ?? ''))
    .map((n) => ({ id: n.node_id, node: n, position: pos.get(n.node_id) ?? { x: 0, y: 0 }, groupId: groupOf.get(n.node_id) ?? null }));
  const seen = new Set<string>();
  const edges: ViewEdge[] = [];
  g.edges.forEach((e: GraphEdge, i) => {
    if (!groupOf.has(e.src) || !groupOf.has(e.dst)) return;
    const source = visible(e.src);
    const target = visible(e.dst);
    if (source === target) return; // internal edge of a collapsed group
    const key = `${source}->${target}`;
    if (source !== e.src || target !== e.dst) {
      if (seen.has(key)) return;
      seen.add(key);
    }
    edges.push({ id: `e${i}:${e.src}->${e.dst}`, source, target, label: e.tensor_name, kind: e.edge_kind });
  });
  return { nodes, groups, edges };
}

/** Persist a node position (absolute) in `ui_layout`. */
export function moveGraphNode(g: GraphDoc, id: string, p: XY): GraphDoc {
  return {
    ...g,
    nodes: g.nodes.map((n) => (n.node_id === id ? { ...n, ui_layout: { ...(n.ui_layout ?? {}), x: p.x, y: p.y } } : n)),
  };
}

/** Persist the positions of many nodes at once (e.g. "pin auto-layout"). */
export function moveGraphNodes(g: GraphDoc, positions: ReadonlyMap<string, XY>): GraphDoc {
  return {
    ...g,
    nodes: g.nodes.map((n) => {
      const p = positions.get(n.node_id);
      return p ? { ...n, ui_layout: { ...(n.ui_layout ?? {}), x: p.x, y: p.y } } : n;
    }),
  };
}

function stripXY(ui: UiLayout | undefined): UiLayout | undefined {
  if (!ui || (!('x' in ui) && !('y' in ui))) return ui;
  const rest: UiLayout = { ...ui };
  delete rest.x;
  delete rest.y;
  return Object.keys(rest).length ? rest : undefined;
}

function withUi<T extends { ui_layout?: UiLayout }>(o: T, ui: UiLayout | undefined): T {
  if (ui === o.ui_layout) return o;
  const next = { ...o };
  if (ui) next.ui_layout = ui;
  else delete next.ui_layout;
  return next;
}

/** True when any node or layer group stores a `ui_layout` position. */
export function hasStoredPositions(g: GraphDoc): boolean {
  const has = (ui: UiLayout | undefined) => !!ui && ('x' in ui || 'y' in ui);
  return g.nodes.some((n) => has(n.ui_layout)) || g.layer_groups.some((lg) => has(lg.ui_layout));
}

/**
 * "Reset layout" (issue #51): drop every stored `ui_layout` position (other
 * `ui_layout` keys such as `collapsed` are kept) so the group-aware auto-layout
 * applies again. Returns `g` itself when there is nothing to reset.
 */
export function resetGraphLayout(g: GraphDoc): GraphDoc {
  if (!hasStoredPositions(g)) return g;
  return {
    ...g,
    nodes: g.nodes.map((n) => withUi(n, stripXY(n.ui_layout))),
    layer_groups: g.layer_groups.map((lg) => withUi(lg, stripXY(lg.ui_layout))),
  };
}

export function setGroupCollapsed(g: GraphDoc, groupId: string, collapsed: boolean): GraphDoc {
  if (!g.layer_groups.some((lg) => lg.group_id === groupId)) return g;
  return {
    ...g,
    layer_groups: g.layer_groups.map((lg) =>
      lg.group_id === groupId ? { ...lg, ui_layout: { ...(lg.ui_layout ?? {}), collapsed } } : lg,
    ),
  };
}

export function isSupernode(n: GraphNode): boolean {
  return n.op_type === 'fused_supernode';
}

/** Member nodes recorded by the FusionPass in a supernode's `attributes.members`. */
export function supernodeMembers(n: GraphNode): GraphNode[] {
  const m = n.attributes?.members;
  return Array.isArray(m) ? (m.filter((x) => isObject(x) && typeof x.node_id === 'string') as GraphNode[]) : [];
}

export function fusionSource(n: GraphNode): string | undefined {
  const s = n.attributes?.fusion_source;
  return typeof s === 'string' ? s : undefined;
}

export function sharding(n: GraphNode): Record<string, unknown> | undefined {
  const s = n.execution?.sharding;
  return isObject(s) ? s : undefined;
}

/** Suggest a fusion group id from member ids (deterministic, unique among `taken`). */
export function suggestGroupId(memberIds: readonly string[], taken: Iterable<string>): string {
  const base = `fuse_${memberIds.map((id) => id.replace(/^dec_/, '')).slice(0, 3).join('_')}`.slice(0, 48);
  const set = new Set(taken);
  if (!set.has(base)) return base;
  for (let i = 2; ; i += 1) if (!set.has(`${base}_${i}`)) return `${base}_${i}`;
}

/** Pass that inserted the node (`execution.sharding.inserted_by`), if any (issue #55). */
export function insertedBy(n: GraphNode): string | undefined {
  const s = sharding(n)?.inserted_by;
  return typeof s === 'string' && s ? s : undefined;
}

/** `src_role → dst_role` of a P-D transfer node, when both are recorded. */
export function transferRoles(n: GraphNode): { src: string; dst: string } | undefined {
  const src = n.attributes?.src_role;
  const dst = n.attributes?.dst_role;
  return typeof src === 'string' && typeof dst === 'string' ? { src, dst } : undefined;
}

const PASS_LABEL: Record<string, string> = { parallelism_sharding_pass: 'the sharding pass' };

/**
 * One-line plain-language explanation of an auto-inserted node, for the Node
 * inspector (issue #55). `undefined` for nodes that come from the source graph.
 */
export function insertedExplanation(n: GraphNode): string | undefined {
  const by = insertedBy(n);
  if (!by) return undefined;
  const who = PASS_LABEL[by] ?? by;
  const roles = transferRoles(n);
  if (n.op_type === 'kv_transfer') return `Inserted by ${who}: KV-cache hand-off from ${roles?.src ?? 'one role'} to ${roles?.dst ?? 'another'}${roles ? '' : ' role'}.`;
  if (n.op_type === 'collective') {
    const a = n.attributes ?? {};
    const kind = typeof a.collective_kind === 'string' ? a.collective_kind.replace(/_/g, '-') : 'collective';
    const par = typeof a.parallelism === 'string' ? `${a.parallelism.toUpperCase()} ` : '';
    const size = typeof a.group_size === 'number' ? ` across ${a.group_size} ranks` : '';
    return `Inserted by ${who}: ${par}${kind}${size}; not part of the source graph.`;
  }
  return `Inserted by ${who}; not part of the source graph.`;
}
