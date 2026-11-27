/**
 * Positions of API-derived Canvas 2 nodes (issue #55).
 *
 * The lowered / patched graph can contain nodes that do not exist in the
 * editable document (e.g. `pd_kv_transfer`, TP all-reduce collectives inserted
 * by the sharding pass). They have no stored position, so they are placed
 * next to what they relate to — never on a row below the whole graph:
 *
 *  - anchor = `attributes.kv_source_nodes`, else the in-edge sources, else the
 *    out-edge targets (first one that has a position);
 *  - a grouped node goes beside its anchor *inside* its group, clear of the
 *    group's other members;
 *  - an ungrouped node goes beside its anchor *outside* every group box and
 *    clear of every other block, at the anchor's height, so the connecting
 *    edge is short and stays within the anchor's own group.
 *
 * The search only moves horizontally (right first, then left; the shorter
 * wins, ties go right) and uses the same `rectsConflict` / `DROP_GAP` rule as
 * drop-time collision resolution (#51). Positions are derived from the
 * document positions every time, so they persist with `ui_layout` edits and
 * "Reset layout" returns them to the automatic result. Pure and deterministic.
 */
import { DROP_GAP, rectsConflict } from './collision';
import type { Rect } from './edgeLabel';
import { GROUP_HEADER, GROUP_PAD, NODE_H, NODE_W, foldedView, graphPositions, supernodeMembers, type FoldedView } from './graph';
import type { XY } from './layout';
import type { GraphDoc, GraphNode } from './types';

/**
 * Height reserved for a derived node: its card carries an extra badge line
 * (`auto`, `src → dst`) on top of the normal head and bound tag.
 */
export const DERIVED_H = NODE_H + 24;

/** Gap between a derived node and its anchor / the blocks it is placed beside. */
export const DERIVED_GAP = 40;

const strings = (v: unknown): string[] => (Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : []);

/**
 * Ids a derived node relates to, in preference order: the KV-cache sources it
 * transfers, then its in-edge sources, then its out-edge targets.
 */
export function anchorCandidates(n: GraphNode, view: GraphDoc): string[] {
  const out: string[] = [];
  const add = (id: string) => {
    if (id !== n.node_id && !out.includes(id)) out.push(id);
  };
  strings(n.attributes?.kv_source_nodes).forEach(add);
  for (const e of view.edges) if (e.dst === n.node_id) add(e.src);
  for (const e of view.edges) if (e.src === n.node_id) add(e.dst);
  return out;
}

const rectAt = (p: XY, h = NODE_H): Rect => ({ x: p.x, y: p.y, width: NODE_W, height: h });

/**
 * Horizontal slot for `rect` that keeps `gap` clearance from every obstacle:
 * scan right from `rightX` and left from `leftX`, return the free x closest
 * to `prefer` (ties go right).
 */
function horizontalSlot(y: number, height: number, rightX: number, leftX: number, prefer: number, obstacles: readonly Rect[], gap: number): number {
  const band = obstacles.filter((o) => y - gap < o.y + o.height && o.y - gap < y + height);
  const at = (x: number): Rect => ({ x, y, width: NODE_W, height });
  let right = rightX;
  for (let guard = 0; guard <= band.length; guard++) {
    const hit = band.filter((o) => rectsConflict(at(right), o, gap));
    if (!hit.length) break;
    right = Math.max(...hit.map((o) => o.x + o.width)) + gap;
  }
  let left = leftX;
  for (let guard = 0; guard <= band.length; guard++) {
    const hit = band.filter((o) => rectsConflict(at(left), o, gap));
    if (!hit.length) break;
    left = Math.min(...hit.map((o) => o.x)) - gap - NODE_W;
  }
  const rFree = !band.some((o) => rectsConflict(at(right), o, gap));
  const lFree = !band.some((o) => rectsConflict(at(left), o, gap));
  if (rFree && (!lFree || Math.abs(right - prefer) <= Math.abs(left - prefer))) return Math.ceil(right);
  if (lFree) return Math.floor(left);
  // Unreachable (scanning right always ends past every obstacle); stay total anyway.
  return Math.ceil(Math.max(rightX, ...band.map((o) => o.x + o.width + gap)));
}

/**
 * Positions for the nodes of `view` (the source graph, an API patch preview or
 * a lowered graph), anchored on the editable `doc` graph so that layout edits
 * persist in the document:
 *  - nodes present in `doc` use their `doc` position;
 *  - fused supernodes use their top-most member's position;
 *  - other API-created nodes are placed beside their anchor (see module doc);
 *    nodes with no positioned anchor go on a row below the graph.
 */
export function resolvePositions(view: GraphDoc, doc: GraphDoc): Map<string, XY> {
  const docPos = graphPositions(doc);
  if (view === doc) return docPos;
  const out = new Map<string, XY>();
  const derived: GraphNode[] = [];
  for (const n of view.nodes) {
    const p = docPos.get(n.node_id);
    if (p) {
      out.set(n.node_id, p);
      continue;
    }
    const memberPos = supernodeMembers(n)
      .map((m) => docPos.get(m.node_id))
      .filter((q): q is XY => !!q)
      .sort((a, b) => a.y - b.y || a.x - b.x);
    if (memberPos.length) out.set(n.node_id, memberPos[0]!);
    else derived.push(n);
  }
  if (derived.length) placeDerivedNodes(view, doc, out, derived);
  return out;
}

/**
 * Place `derived` nodes of `view` into `pos` (mutated; it already holds every
 * other node). Grouped nodes first (they may widen their group box), then
 * ungrouped ones against the final blocks; derived nodes are placed in graph
 * order, each one an obstacle for the next.
 */
function placeDerivedNodes(view: GraphDoc, doc: GraphDoc, pos: Map<string, XY>, derived: GraphNode[]): void {
  const known = new Set(view.layer_groups.map((lg) => lg.group_id));
  const groupOf = (n: GraphNode | undefined) => (n?.layer_group_id && known.has(n.layer_group_id) ? n.layer_group_id : null);
  const byId = new Map(view.nodes.map((n) => [n.node_id, n]));
  // At least the #51 drop clearance; a full block gap keeps the short edge readable.
  const gap = Math.max(DROP_GAP, DERIVED_GAP);
  const unplaced: GraphNode[] = [];
  const derivedIds = new Set(derived.map((n) => n.node_id));

  const anchorOf = (n: GraphNode): string | undefined => anchorCandidates(n, view).find((id) => pos.has(id));
  const blocksOf = (): { fv: FoldedView; rects: Map<string, Rect> } => {
    const sub: GraphDoc = { ...view, nodes: view.nodes.filter((m) => pos.has(m.node_id)) };
    const fv = foldedView(sub, pos, doc);
    const rects = new Map<string, Rect>();
    for (const g of fv.groups) {
      const r = { x: g.position.x, y: g.position.y, width: g.width, height: g.height };
      // Grow an expanded box over members drawn taller than NODE_H (derived nodes).
      if (!g.collapsed) for (const id of g.memberIds) if (derivedIds.has(id)) r.height = Math.max(r.height, pos.get(id)!.y + DERIVED_H + GROUP_PAD - r.y);
      rects.set(`group:${g.id}`, r);
    }
    for (const v of fv.nodes) if (v.groupId === null) rects.set(v.id, rectAt(v.position, derivedIds.has(v.id) ? DERIVED_H : NODE_H));
    return { fv, rects };
  };

  // 1. Grouped derived nodes: beside the anchor inside their group, clear of the
  //    other members; the box may grow sideways but never into a foreign block.
  for (const n of derived) {
    const gid = groupOf(n);
    if (gid === null) continue;
    const sameGroup = (id: string) => groupOf(byId.get(id)) === gid;
    const anchorId = anchorCandidates(n, view).find((id) => pos.has(id) && sameGroup(id));
    const siblings = view.nodes.filter((m) => m.node_id !== n.node_id && sameGroup(m.node_id) && pos.has(m.node_id));
    let a = anchorId ? pos.get(anchorId) : undefined;
    if (!a && siblings.length) {
      const pts = siblings.map((m) => pos.get(m.node_id)!);
      a = { x: Math.min(...pts.map((p) => p.x)), y: Math.min(...pts.map((p) => p.y)) };
    }
    if (!a) {
      unplaced.push(n);
      continue;
    }
    const obstacles = siblings.map((m) => rectAt(pos.get(m.node_id)!, derivedIds.has(m.node_id) ? DERIVED_H : NODE_H));
    // A foreign block must stay clear of this group's (padded) box.
    for (const [id, r] of blocksOf().rects)
      if (id !== `group:${gid}`) obstacles.push({ x: r.x - GROUP_PAD, y: r.y - GROUP_PAD - GROUP_HEADER, width: r.width + 2 * GROUP_PAD, height: r.height + 2 * GROUP_PAD + GROUP_HEADER });
    const x = horizontalSlot(a.y, DERIVED_H, a.x + NODE_W + DERIVED_GAP, a.x - NODE_W - DERIVED_GAP, a.x, obstacles, gap);
    pos.set(n.node_id, { x, y: a.y });
  }

  // 2. Ungrouped derived nodes: outside every block, at the anchor's height.
  const { fv, rects } = blocksOf();
  const obstacles = [...rects.values()];
  const collapsedOf = new Map<string, Rect>();
  for (const g of fv.groups) if (g.collapsed) for (const id of g.memberIds) collapsedOf.set(id, rects.get(`group:${g.id}`)!);
  for (const n of derived) {
    if (groupOf(n) !== null) continue;
    const anchorId = anchorOf(n);
    if (!anchorId) {
      unplaced.push(n);
      continue;
    }
    // A collapsed group is drawn as one card: anchor on the card.
    const a: Rect = collapsedOf.get(anchorId) ?? rectAt(pos.get(anchorId)!);
    const x = horizontalSlot(a.y, DERIVED_H, a.x + a.width + DERIVED_GAP, a.x - NODE_W - DERIVED_GAP, a.x, obstacles, gap);
    pos.set(n.node_id, { x, y: a.y });
    obstacles.push(rectAt({ x, y: a.y }, DERIVED_H));
  }

  // 3. No anchor at all: a row below the graph (still clear of everything).
  if (unplaced.length) {
    const all = [...blocksOf().rects.values()];
    const baseY = all.length ? Math.max(...all.map((r) => r.y + r.height)) + DERIVED_GAP + GROUP_PAD + GROUP_HEADER : 60;
    const baseX = all.length ? Math.min(...all.map((r) => r.x)) : 60;
    unplaced.forEach((n, i) => pos.set(n.node_id, { x: baseX + i * (NODE_W + DERIVED_GAP), y: baseY }));
  }
}
