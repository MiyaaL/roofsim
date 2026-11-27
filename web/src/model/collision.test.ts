/**
 * Drop-time collision resolution (issue #51): after any drag the #29 geometry
 * invariants hold, the result is deterministic, unmoved blocks never move.
 */
import { describe, expect, it } from 'vitest';
import { F, clone } from '../test/fixtures';
import { DROP_GAP, graphBlocks, nearestFreeOffset, rectsConflict, resolveGraphDrop } from './collision';
import { foldedView, graphPositions, GROUP_HEADER, GROUP_PAD, hasStoredPositions, moveGraphNodes, NODE_H, NODE_W, resetGraphLayout, setGroupCollapsed, type FoldedView } from './graph';
import type { XY } from './layout';
import type { GraphDoc } from './types';
import denseGqa from '../../../configs/graphs/mini_dense_gqa.simgraph.json';
import sparseMoe from '../../../configs/graphs/mini_sparse_moe.simgraph.json';
import mlaSparse from '../../../configs/graphs/mini_mla_sparse.simgraph.json';

type R = { x: number; y: number; width: number; height: number };
const hit = (a: R, b: R) => rectsConflict(a, b, 0);

/** The #29 invariants on the folded view (same as graphLayout.test.ts). */
function violations(v: FoldedView): string[] {
  const out: string[] = [];
  const ops = v.nodes.map((n) => ({ id: n.id, g: n.groupId, r: { x: n.position.x, y: n.position.y, width: NODE_W, height: NODE_H } }));
  const groups = v.groups.map((g) => ({
    id: g.id,
    r: { x: g.position.x, y: g.position.y, width: g.width, height: g.height },
    head: { x: g.position.x, y: g.position.y, width: g.width, height: GROUP_PAD + GROUP_HEADER - 4 },
  }));
  for (let i = 0; i < ops.length; i++) for (let j = i + 1; j < ops.length; j++) if (hit(ops[i]!.r, ops[j]!.r)) out.push(`op/op ${ops[i]!.id}~${ops[j]!.id}`);
  for (let i = 0; i < groups.length; i++) for (let j = i + 1; j < groups.length; j++) if (hit(groups[i]!.r, groups[j]!.r)) out.push(`group/group ${groups[i]!.id}~${groups[j]!.id}`);
  for (const o of ops)
    for (const g of groups) {
      if (o.g !== g.id && hit(o.r, g.r)) out.push(`op-in-foreign-group ${o.id}@${g.id}`);
      if (hit(o.r, g.head)) out.push(`header-covered ${g.id} by ${o.id}`);
    }
  // A group box encloses its own members with the standard padding.
  for (const g of v.groups) {
    if (g.collapsed) continue;
    for (const id of g.memberIds) {
      const p = v.nodes.find((n) => n.id === id)!.position;
      if (p.x - GROUP_PAD < g.position.x || p.y - GROUP_PAD - GROUP_HEADER < g.position.y || p.x + NODE_W + GROUP_PAD > g.position.x + g.width || p.y + NODE_H + GROUP_PAD > g.position.y + g.height)
        out.push(`member ${id} not padded inside ${g.id}`);
    }
  }
  return out;
}

const SAMPLES: [string, GraphDoc][] = [
  ['mini_dense_gqa', denseGqa as unknown as GraphDoc],
  ['mini_sparse_moe', sparseMoe as unknown as GraphDoc],
  ['mini_mla_sparse', mlaSparse as unknown as GraphDoc],
  ['fixture sample_graph', F.sampleGraph.body],
];

const translate = (g: GraphDoc, ids: readonly string[], d: XY): GraphDoc => {
  const pos = graphPositions(g);
  return moveGraphNodes(g, new Map(ids.map((id) => [id, { x: pos.get(id)!.x + d.x, y: pos.get(id)!.y + d.y }])));
};
const moveTo = (g: GraphDoc, id: string, p: XY) => moveGraphNodes(g, new Map([[id, p]]));
const groupMembers = (g: GraphDoc, gid: string) => g.nodes.filter((n) => n.layer_group_id === gid).map((n) => n.node_id);
const blockRect = (g: GraphDoc, id: string) => graphBlocks(g).find((b) => b.id === id)!.rect;

describe('rectsConflict / nearestFreeOffset', () => {
  const a = { x: 0, y: 0, width: 100, height: 50 };
  it('treats touching at exactly the gap as free', () => {
    expect(rectsConflict(a, { x: 110, y: 0, width: 10, height: 10 }, 10)).toBe(false);
    expect(rectsConflict(a, { x: 109, y: 0, width: 10, height: 10 }, 10)).toBe(true);
    expect(rectsConflict(a, { x: 100, y: 0, width: 10, height: 10 }, 0)).toBe(false);
  });

  it('returns zero when already free', () => {
    expect(nearestFreeOffset([a], [{ x: 300, y: 300, width: 10, height: 10 }], 16)).toEqual({ x: 0, y: 0 });
    expect(nearestFreeOffset([a], [], 16)).toEqual({ x: 0, y: 0 });
    expect(nearestFreeOffset([], [a], 16)).toEqual({ x: 0, y: 0 });
  });

  it('pushes to the nearest side', () => {
    // Obstacle overlaps the bottom 10 px of `a`: moving up by 10 + gap is shortest.
    const o = { x: -20, y: 40, width: 200, height: 200 };
    expect(nearestFreeOffset([a], [o], 16)).toEqual({ x: 0, y: -26 });
    // Overlapping the right 5 px: move left.
    const r = { x: 95, y: -100, width: 50, height: 300 };
    expect(nearestFreeOffset([a], [r], 0)).toEqual({ x: -5, y: 0 });
  });

  it('is deterministic on ties (prefers the smaller |dy|, then up, then left)', () => {
    const o = { x: 0, y: 0, width: 100, height: 50 };
    const d1 = nearestFreeOffset([a], [o], 0);
    const d2 = nearestFreeOffset([a], [o], 0);
    expect(d1).toEqual(d2);
    expect(d1).toEqual({ x: 0, y: -50 });
  });

  it('moves a rigid set so that none of its rects conflicts', () => {
    const moving = [a, { x: 200, y: 0, width: 50, height: 50 }];
    const obstacles = [
      { x: 210, y: 10, width: 20, height: 20 },
      { x: 0, y: 60, width: 400, height: 400 },
    ];
    const d = nearestFreeOffset(moving, obstacles, 8);
    for (const m of moving) for (const o of obstacles) expect(rectsConflict({ ...m, x: m.x + d.x, y: m.y + d.y }, o, 8)).toBe(false);
  });

  it('always finds a free position in a crowded field', () => {
    const obstacles: R[] = [];
    for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) obstacles.push({ x: i * 120, y: j * 90, width: 110, height: 80 });
    const d = nearestFreeOffset([{ x: 130, y: 100, width: 100, height: 60 }], obstacles, 16);
    for (const o of obstacles) expect(rectsConflict({ x: 130 + d.x, y: 100 + d.y, width: 100, height: 60 }, o, 16)).toBe(false);
  });
});

describe('resolveGraphDrop keeps the #29 invariants after any drag', () => {
  it.each(SAMPLES)('%s: every group dropped onto every other group', (_n, sample) => {
    const g0 = clone(sample);
    const groups = g0.layer_groups.map((lg) => lg.group_id).filter((gid) => groupMembers(g0, gid).length);
    expect(groups.length).toBeGreaterThan(1);
    for (const a of groups)
      for (const b of groups) {
        if (a === b) continue;
        const ra = blockRect(g0, `group:${a}`);
        const rb = blockRect(g0, `group:${b}`);
        const dropped = translate(g0, groupMembers(g0, a), { x: rb.x - ra.x + 10, y: rb.y - ra.y + 10 });
        expect(violations(foldedView(dropped)).length, `${a} onto ${b} overlaps before resolution`).toBeGreaterThan(0);
        const fixed = resolveGraphDrop(dropped, groupMembers(g0, a));
        expect(violations(foldedView(fixed)), `${a} onto ${b}`).toEqual([]);
        // Rigid: members keep their relative positions.
        const p0 = graphPositions(dropped);
        const p1 = graphPositions(fixed);
        const ids = groupMembers(g0, a);
        const d = { x: p1.get(ids[0]!)!.x - p0.get(ids[0]!)!.x, y: p1.get(ids[0]!)!.y - p0.get(ids[0]!)!.y };
        for (const id of ids) expect({ x: p1.get(id)!.x - p0.get(id)!.x, y: p1.get(id)!.y - p0.get(id)!.y }).toEqual(d);
        // Unmoved nodes never move.
        for (const n of g0.nodes) if (!ids.includes(n.node_id)) expect(p1.get(n.node_id)).toEqual(p0.get(n.node_id));
      }
  });

  it.each(SAMPLES)('%s: every op dropped onto every other op (inside and across groups)', (_n, sample) => {
    const g0 = clone(sample);
    const pos = graphPositions(g0);
    for (const a of g0.nodes)
      for (const b of g0.nodes) {
        if (a === b) continue;
        const target = pos.get(b.node_id)!;
        const dropped = moveTo(g0, a.node_id, { x: target.x + 7, y: target.y + 5 });
        const fixed = resolveGraphDrop(dropped, [a.node_id]);
        expect(violations(foldedView(fixed)), `${a.node_id} onto ${b.node_id}`).toEqual([]);
      }
  });

  it.each(SAMPLES)('%s: grouped op dragged out of its group / ungrouped op dragged into a group', (_n, sample) => {
    const g0 = clone(sample);
    const pos = graphPositions(g0);
    const blocks = graphBlocks(g0);
    for (const n of g0.nodes)
      for (const b of blocks) {
        // Drop the op in the middle of every block and just right of it.
        for (const p of [
          { x: Math.round(b.rect.x + b.rect.width / 2 - NODE_W / 2), y: Math.round(b.rect.y + b.rect.height / 2 - NODE_H / 2) },
          { x: Math.round(b.rect.x + b.rect.width + 4), y: Math.round(b.rect.y + 4) },
          { x: Math.round(b.rect.x + 3), y: Math.round(b.rect.y + 2) }, // on the header
        ]) {
          const fixed = resolveGraphDrop(moveTo(g0, n.node_id, p), [n.node_id]);
          expect(violations(foldedView(fixed)), `${n.node_id} → ${b.id} @ ${p.x},${p.y}`).toEqual([]);
        }
      }
    expect(pos.size).toBe(g0.nodes.length);
  });

  it('collapsed group cards are blocks too', () => {
    let g = clone(sparseMoe as unknown as GraphDoc);
    const gids = g.layer_groups.map((lg) => lg.group_id).filter((gid) => groupMembers(g, gid).length);
    g = setGroupCollapsed(g, gids[0]!, true);
    const ra = blockRect(g, `group:${gids[0]}`);
    const rb = blockRect(g, `group:${gids[1]}`);
    expect(ra.width).toBe(NODE_W + 40);
    const dropped = translate(g, groupMembers(g, gids[0]!), { x: rb.x - ra.x + 20, y: rb.y - ra.y + 20 });
    const fixed = resolveGraphDrop(dropped, groupMembers(g, gids[0]!));
    const b = graphBlocks(fixed);
    for (let i = 0; i < b.length; i++) for (let j = i + 1; j < b.length; j++) expect(rectsConflict(b[i]!.rect, b[j]!.rect), `${b[i]!.id} ~ ${b[j]!.id}`).toBe(false);
  });

  it('measured (taller) node sizes are respected', () => {
    const g0 = clone(denseGqa as unknown as GraphDoc);
    const [a, b] = g0.nodes.filter((n) => !n.layer_group_id).length >= 2 ? g0.nodes.filter((n) => !n.layer_group_id) : g0.nodes;
    const pb = graphPositions(g0).get(b!.node_id)!;
    const sizes = new Map(g0.nodes.map((n) => [n.node_id, { width: NODE_W, height: 90 }]));
    const fixed = resolveGraphDrop(moveTo(g0, a!.node_id, { x: pb.x, y: pb.y + NODE_H + 2 }), [a!.node_id], { sizes });
    const p = graphPositions(fixed);
    const ra = { ...p.get(a!.node_id)!, width: NODE_W, height: 90 };
    for (const n of fixed.nodes) if (n.node_id !== a!.node_id) expect(rectsConflict(ra, { ...p.get(n.node_id)!, width: NODE_W, height: 90 })).toBe(false);
  });

  it('is deterministic and a no-op when nothing collides', () => {
    const g0 = clone(sparseMoe as unknown as GraphDoc);
    const id = g0.nodes[0]!.node_id;
    const far = moveTo(g0, id, { x: -2000, y: -2000 });
    // Far away from everything, but its group box now spans the gap: the group is pushed.
    const r1 = resolveGraphDrop(far, [id]);
    const r2 = resolveGraphDrop(far, [id]);
    expect(r1).toEqual(r2);
    expect(violations(foldedView(r1))).toEqual([]);
    // Unknown / empty moved sets return the same document.
    expect(resolveGraphDrop(g0, [])).toBe(g0);
    expect(resolveGraphDrop(g0, ['no-such-node'])).toBe(g0);
    expect(resolveGraphDrop(g0, [id])).toBe(g0);
  });

  it('keeps a stored overlapping layout of unmoved blocks as is (no crash)', () => {
    const g0 = clone(sparseMoe as unknown as GraphDoc);
    const gids = g0.layer_groups.map((lg) => lg.group_id).filter((gid) => groupMembers(g0, gid).length);
    const ra = blockRect(g0, `group:${gids[0]}`);
    const rb = blockRect(g0, `group:${gids[1]}`);
    const overlapped = translate(g0, groupMembers(g0, gids[1]!), { x: ra.x - rb.x + 5, y: ra.y - rb.y + 5 });
    expect(() => foldedView(overlapped)).not.toThrow();
    expect(violations(foldedView(overlapped)).length).toBeGreaterThan(0);
    // An unrelated ungrouped node drop does not rewrite the overlapping groups.
    const loose = overlapped.nodes.find((n) => !n.layer_group_id)!;
    const before = graphPositions(overlapped);
    const after = graphPositions(resolveGraphDrop(overlapped, [loose.node_id]));
    for (const id of [...groupMembers(g0, gids[0]!), ...groupMembers(g0, gids[1]!)]) expect(after.get(id)).toEqual(before.get(id));
    // Reset layout fixes it.
    expect(violations(foldedView(resetGraphLayout(overlapped)))).toEqual([]);
  });

  it('keeps DROP_GAP clearance between the dropped block and its neighbours', () => {
    const g0 = clone(sparseMoe as unknown as GraphDoc);
    const gids = g0.layer_groups.map((lg) => lg.group_id).filter((gid) => groupMembers(g0, gid).length);
    const ra = blockRect(g0, `group:${gids[1]}`);
    const rb = blockRect(g0, `group:${gids[0]}`);
    const fixed = resolveGraphDrop(translate(g0, groupMembers(g0, gids[1]!), { x: rb.x - ra.x, y: rb.y - ra.y }), groupMembers(g0, gids[1]!));
    const moved = blockRect(fixed, `group:${gids[1]}`);
    for (const b of graphBlocks(fixed)) if (b.id !== `group:${gids[1]}`) expect(rectsConflict(moved, b.rect, DROP_GAP)).toBe(false);
  });
});

describe('resetGraphLayout', () => {
  it('drops every stored position, keeps collapsed and other ui_layout keys, restores the auto-layout', () => {
    const g0 = clone(sparseMoe as unknown as GraphDoc);
    const auto = graphPositions(g0);
    expect(hasStoredPositions(g0)).toBe(false);
    expect(resetGraphLayout(g0)).toBe(g0);
    const gid = g0.layer_groups[0]!.group_id;
    let g = translate(g0, g0.nodes.map((n) => n.node_id), { x: 33, y: -17 });
    g = setGroupCollapsed(g, gid, true);
    g = { ...g, nodes: g.nodes.map((n, i) => (i === 0 ? { ...n, ui_layout: { ...n.ui_layout, note: 'keep' } } : n)) };
    g = { ...g, layer_groups: g.layer_groups.map((lg) => (lg.group_id === gid ? { ...lg, ui_layout: { ...lg.ui_layout, x: 1, y: 2 } } : lg)) };
    expect(hasStoredPositions(g)).toBe(true);
    const r = resetGraphLayout(g);
    expect(hasStoredPositions(r)).toBe(false);
    expect(r.layer_groups.find((lg) => lg.group_id === gid)!.ui_layout).toEqual({ collapsed: true });
    expect(r.nodes[0]!.ui_layout).toEqual({ note: 'keep' });
    for (const n of r.nodes.slice(1)) expect('ui_layout' in n).toBe(false);
    const after = graphPositions(r);
    for (const [id, p] of auto) expect(after.get(id)).toEqual(p);
  });
});
