/** Maps a (folded) SimGraph view to React Flow nodes/edges. No React here besides types. */
import type { Edge, Node } from '@xyflow/react';
import type { GraphDoc, GraphNode } from '../model/types';
import { foldedView, GROUP_HEADER, NODE_H, NODE_W, resolvePositions, supernodeMembers, isSupernode } from '../model/graph';
import type { NodeBound } from '../model/results';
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
  opts: { selected: readonly string[]; bounds: Map<string, NodeBound>; expanded: ReadonlySet<string> },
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
    nodes.push({
      id: v.id,
      type: 'op',
      position: v.position,
      selected: sel.has(v.id),
      zIndex: 2,
      style: { width: NODE_W, minHeight: NODE_H },
      data: { node: v.node, bound: opts.bounds.get(v.id), members, expanded: opts.expanded.has(v.id), derived: !inDoc.has(v.id), groupId: v.groupId } satisfies OpNodeData,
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
    zIndex: 1,
    data: { obstacles },
  }));
  return { nodes, edges };
}
