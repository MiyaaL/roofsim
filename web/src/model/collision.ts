/**
 * Drop-time collision resolution for Canvas 2 (issue #51).
 *
 * A drag (of an op node, a selection, or a whole layer group) must never end
 * with Canvas 2 in an overlapping state. On drop, `resolveGraphDrop` pushes the
 * moved block(s) to the nearest non-overlapping position so that the issue #29
 * geometry invariants hold: no op/op intersection, no op inside a foreign group
 * box, no group/group intersection (hence no covered group header).
 *
 * Pure and deterministic: the same document, moved set and sizes always give
 * the same result. Blocks that were *not* moved are never touched, so a stored
 * layout that already overlaps is kept as is (only "Reset layout" rewrites it).
 */
import type { Rect } from './edgeLabel';
import { GROUP_PAD, NODE_H, NODE_W, foldedView, graphPositions, moveGraphNodes } from './graph';
import type { XY } from './layout';
import type { GraphDoc } from './types';

export type Size = { width: number; height: number };

/** Minimum clearance (flow px) between a dropped block and any other block. */
export const DROP_GAP = 16;

/** True when `a` and `b` are closer than `gap` on both axes (touching at exactly `gap` is fine). */
export function rectsConflict(a: Rect, b: Rect, gap = 0): boolean {
  return a.x - gap < b.x + b.width && b.x - gap < a.x + a.width && a.y - gap < b.y + b.height && b.y - gap < a.y + a.height;
}

const shift = (r: Rect, d: XY): Rect => ({ x: r.x + d.x, y: r.y + d.y, width: r.width, height: r.height });

/**
 * Smallest integer translation `d` such that no rect of `moving` (translated
 * rigidly by `d`) conflicts with any `obstacle` (keeping `gap` clearance).
 *
 * Candidates are the translations that put a moving rect flush (at `gap`)
 * against an obstacle edge on each axis, plus 0; they are tried in order of
 * Euclidean length, ties broken by |dy|, then dy, then dx — fully
 * deterministic. A free candidate always exists (right of every obstacle).
 */
export function nearestFreeOffset(moving: readonly Rect[], obstacles: readonly Rect[], gap = DROP_GAP): XY {
  const free = (d: XY) => moving.every((m) => obstacles.every((o) => !rectsConflict(shift(m, d), o, gap)));
  const zero = { x: 0, y: 0 };
  if (!moving.length || !obstacles.length || free(zero)) return zero;
  const xs = new Set<number>([0]);
  const ys = new Set<number>([0]);
  for (const m of moving)
    for (const o of obstacles) {
      xs.add(Math.floor(o.x - gap - (m.x + m.width)));
      xs.add(Math.ceil(o.x + o.width + gap - m.x));
      ys.add(Math.floor(o.y - gap - (m.y + m.height)));
      ys.add(Math.ceil(o.y + o.height + gap - m.y));
    }
  const cands: XY[] = [];
  for (const x of xs) for (const y of ys) cands.push({ x, y });
  cands.sort((a, b) => a.x * a.x + a.y * a.y - (b.x * b.x + b.y * b.y) || Math.abs(a.y) - Math.abs(b.y) || a.y - b.y || a.x - b.x);
  for (const d of cands) if (free(d)) return d;
  // Unreachable (the right-most x candidate with dy = 0 is always free); stay total anyway.
  const right = Math.max(...obstacles.map((o) => o.x + o.width));
  const left = Math.min(...moving.map((m) => m.x));
  return { x: Math.ceil(right + gap - left), y: 0 };
}

export interface GraphBlock {
  /** `group:<id>` for a layer group, the node id for an ungrouped op. */
  id: string;
  rect: Rect;
  /** Document node ids drawn inside the block (all members for a group). */
  members: string[];
}

function opRect(id: string, p: XY, sizes: ReadonlyMap<string, Size>): Rect {
  const s = sizes.get(id);
  return { x: p.x, y: p.y, width: Math.max(NODE_W, s?.width ?? 0), height: Math.max(NODE_H, s?.height ?? 0) };
}

/**
 * Canvas 2 blocks of a document: one per layer group (expanded box or
 * collapsed card, as drawn by `foldedView`, grown to cover members that are
 * measured taller than `NODE_H`) and one per ungrouped op node.
 */
export function graphBlocks(g: GraphDoc, pos: ReadonlyMap<string, XY> = graphPositions(g), sizes: ReadonlyMap<string, Size> = new Map()): GraphBlock[] {
  const fv = foldedView(g, new Map(pos), g);
  const blocks: GraphBlock[] = [];
  for (const gr of fv.groups) {
    const s = sizes.get(`group:${gr.id}`);
    let rect: Rect = { x: gr.position.x, y: gr.position.y, width: gr.width, height: gr.height };
    if (gr.collapsed) {
      rect = { ...rect, width: Math.max(rect.width, s?.width ?? 0), height: Math.max(rect.height, s?.height ?? 0) };
    } else {
      let right = rect.x + rect.width;
      let bottom = rect.y + rect.height;
      for (const id of gr.memberIds) {
        const r = opRect(id, pos.get(id) ?? { x: 0, y: 0 }, sizes);
        right = Math.max(right, r.x + r.width + GROUP_PAD);
        bottom = Math.max(bottom, r.y + r.height + GROUP_PAD);
      }
      rect = { ...rect, width: right - rect.x, height: bottom - rect.y };
    }
    blocks.push({ id: `group:${gr.id}`, rect, members: gr.memberIds });
  }
  for (const n of fv.nodes) if (n.groupId === null) blocks.push({ id: n.id, rect: opRect(n.id, n.position, sizes), members: [n.id] });
  return blocks;
}

/**
 * Resolve collisions after `moved` document nodes were dropped at their
 * current `ui_layout` position:
 *  1. inside each expanded group, the moved members (as one rigid set) are
 *     pushed off the unmoved siblings;
 *  2. every block containing a moved node (as one rigid set) is pushed off the
 *     unmoved blocks — this also handles a group box that grew because a
 *     member was dragged out of it.
 * Returns `g` itself when nothing has to move.
 */
export function resolveGraphDrop(g: GraphDoc, moved: Iterable<string>, opts: { sizes?: ReadonlyMap<string, Size>; gap?: number } = {}): GraphDoc {
  const sizes = opts.sizes ?? new Map<string, Size>();
  const gap = opts.gap ?? DROP_GAP;
  const docIds = new Set(g.nodes.map((n) => n.node_id));
  const movedSet = new Set([...moved].filter((id) => docIds.has(id)));
  if (!movedSet.size) return g;
  const pos = new Map(graphPositions(g));
  const changed = new Set<string>();
  const translate = (ids: Iterable<string>, d: XY) => {
    if (!d.x && !d.y) return;
    for (const id of ids) {
      const p = pos.get(id)!;
      pos.set(id, { x: p.x + d.x, y: p.y + d.y });
      changed.add(id);
    }
  };

  // 1. Op/op inside each expanded group the moved nodes belong to.
  const fv = foldedView(g, pos, g);
  for (const gr of [...fv.groups].sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))) {
    if (gr.collapsed) continue;
    const mine = gr.memberIds.filter((id) => movedSet.has(id));
    if (!mine.length) continue;
    const others = gr.memberIds.filter((id) => !movedSet.has(id));
    const d = nearestFreeOffset(
      mine.map((id) => opRect(id, pos.get(id)!, sizes)),
      others.map((id) => opRect(id, pos.get(id)!, sizes)),
      gap,
    );
    translate(mine, d);
  }

  // 2. Block level (groups, ungrouped ops).
  const blocks = graphBlocks(g, pos, sizes);
  const movingBlocks = blocks.filter((b) => b.members.some((id) => movedSet.has(id)));
  const fixed = blocks.filter((b) => !b.members.some((id) => movedSet.has(id)));
  const d = nearestFreeOffset(
    movingBlocks.map((b) => b.rect),
    fixed.map((b) => b.rect),
    gap,
  );
  translate(
    movingBlocks.flatMap((b) => b.members),
    d,
  );

  if (!changed.size) return g;
  return moveGraphNodes(g, new Map([...changed].map((id) => [id, pos.get(id)!])));
}
