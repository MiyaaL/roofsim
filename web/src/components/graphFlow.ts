/** Maps a (folded) SimGraph view to React Flow nodes/edges. No React here besides types. */
import type { Edge, Node } from '@xyflow/react';
import type { GraphDoc, GraphNode } from '../model/types';
import { foldedView, GROUP_HEADER, insertedBy, NODE_H, NODE_W, supernodeMembers, isSupernode, transferRoles } from '../model/graph';
import { resolvePositions } from '../model/placement';
import { unbilledTag, type NodeBound } from '../model/results';
import type { Rect } from '../model/edgeLabel';
import type { PlacedEdgeData } from './flowExtras';

export type OpNodeData = {
  node: GraphNode;
  bound?: NodeBound;
  members: { node: GraphNode; bound?: NodeBound }[];
  expanded: boolean;
  /** True when the node does not exist in the editable document (API-created). */
  derived: boolean;
  /** Layer group the node is drawn in (`null` = ungrouped). */
  groupId: string | null;
  /** Pass that inserted the node (`execution.sharding.inserted_by`), shown as an `auto` badge (#55). */
  insertedBy?: string;
  /** `src_role → dst_role` of a P-D transfer node. */
  transfer?: { src: string; dst: string };
  /**
   * Set when a simulation step is shown but has no cost row for this node
   * (e.g. `pd_kv_transfer` under decode): the muted-state tag, e.g. `billed on prefill`.
   */
  unbilled?: string;
};

export type GroupNodeData = {
  groupId: string;
  title: string;
  repeat: number;
  collapsed: boolean;
  count: number;
  stage: string;
  width: number;
  height: number;
};

export function graphFlow(
  view: GraphDoc,
  doc: GraphDoc,
  opts: {
    selected: readonly string[];
    bounds: Map<string, NodeBound>;
    expanded: ReadonlySet<string>;
    /** Role of the simulated step the bounds come from (`null` = none / unknown). */
    stepRole?: string | null;
  },
): { nodes: Node[]; edges: Edge<PlacedEdgeData>[] } {
  const pos = resolvePositions(view, doc);
  const fv = foldedView(view, pos, doc);
  const inDoc = new Set(doc.nodes.map((n) => n.node_id));
  const sel = new Set(opts.selected);
  const nodes: Node[] = [];
  for (const g of fv.groups) {
    nodes.push({
      id: `group:${g.id}`,
      type: g.collapsed ? 'groupCard' : 'groupBox',
      position: g.position,
      zIndex: g.collapsed ? 1 : -1,
      selectable: false,
      draggable: true,
      // Issue #51: an expanded group moves only by its header; its body lets
      // pointer events through to the pane, so a drag there pans the canvas.
      // A collapsed card is node-sized and stays draggable as a whole.
      ...(g.collapsed ? {} : { dragHandle: '.group-head' }),
      style: g.collapsed ? { width: g.width, height: g.height } : { width: g.width, height: g.height, pointerEvents: 'none' as const },
      data: {
        groupId: g.id,
        title: g.group.display_name ?? g.id,
        repeat: g.repeat,
        collapsed: g.collapsed,
        count: g.memberIds.length,
        stage: g.group.stage,
        width: g.width,
        height: g.height,
      } satisfies GroupNodeData,
    });
  }
  for (const v of fv.nodes) {
    const members = isSupernode(v.node) ? supernodeMembers(v.node).map((m) => ({ node: m, bound: opts.bounds.get(m.node_id) })) : [];
    const bound = opts.bounds.get(v.id);
    // Issue #55: with a simulated step on screen, a node it does not bill is drawn muted, not hidden.
    const billed = !!bound || members.some((m) => !!m.bound);
    const billingRole = typeof v.node.attributes?.src_role === 'string' ? v.node.attributes.src_role : null;
    const unbilled = opts.bounds.size && !billed ? unbilledTag(billingRole, opts.stepRole ?? null) : undefined;
    const by = insertedBy(v.node);
    const transfer = transferRoles(v.node);
    nodes.push({
      id: v.id,
      type: 'op',
      position: v.position,
      selected: sel.has(v.id),
      zIndex: 2,
      style: { width: NODE_W, minHeight: NODE_H },
      data: {
        node: v.node,
        bound,
        members,
        expanded: opts.expanded.has(v.id),
        derived: !inDoc.has(v.id),
        groupId: v.groupId,
        ...(by ? { insertedBy: by } : {}),
        ...(transfer ? { transfer } : {}),
        ...(unbilled ? { unbilled } : {}),
      } satisfies OpNodeData,
    });
  }
  // Edge labels must not cover group titles (issue #31): every group header and
  // collapsed card is an obstacle for label placement (see PlacedLabelEdge).
  const obstacles: Rect[] = fv.groups.map((g) =>
    g.collapsed ? { x: g.position.x, y: g.position.y, width: g.width, height: g.height } : { x: g.position.x, y: g.position.y, width: g.width, height: GROUP_HEADER },
  );
  const edges: Edge<PlacedEdgeData>[] = fv.edges.map((e) => ({
    id: e.id,
    type: 'placed',
    source: e.source,
    target: e.target,
    label: e.label,
    className: e.kind ? `gedge kind-${e.kind}` : 'gedge',
    // Issue #55: control edges (ordering / hand-off, no tensor) are dashed; see the edge legend.
    ...(e.kind === 'control' ? { style: { strokeDasharray: '6 4' }, ariaLabel: `control edge ${e.source} → ${e.target}` } : {}),
    zIndex: 1,
    data: { obstacles },
  }));
  return { nodes, edges };
}
