/**
 * Placement of API-derived Canvas 2 nodes (issue #55): an inserted node sits
 * beside what it relates to (not on a row below the graph), keeps the #29 /
 * #51 geometry invariants, follows persisted `ui_layout` and returns to the
 * automatic result on "Reset layout".
 */
import { describe, expect, it } from 'vitest';
import { F, clone } from '../test/fixtures';
import { rectsConflict, resolveGraphDrop } from './collision';
import { foldedView, graphPositions, GROUP_HEADER, GROUP_PAD, moveGraphNode, moveGraphNodes, NODE_H, NODE_W, resetGraphLayout, setGroupCollapsed } from './graph';
import { anchorCandidates, DERIVED_H, resolvePositions } from './placement';
import type { XY } from './layout';
import type { GraphDoc, GraphNode } from './types';
import denseGqa from '../../../configs/graphs/mini_dense_gqa.simgraph.json';
import sparseMoe from '../../../configs/graphs/mini_sparse_moe.simgraph.json';
import mlaSparse from '../../../configs/graphs/mini_mla_sparse.simgraph.json';

type R = { x: number; y: number; width: number; height: number };

/**
 * Bound (flow px) on the distance between a kv_transfer's centre and its
 * source's centre (the e2e test uses the same number, scaled by the zoom).
 * The node sits outside its source's group box, so the bound covers half the
 * widest sample group (706 px) plus the gap and one node width.
 */
const MAX_ANCHOR_DIST = 560;

/** Horizontal gap between the derived node and the box (group or op) it sits beside. */
function sideGap(p: XY, box: R): number {
  return p.x >= box.x + box.width ? p.x - (box.x + box.width) : box.x - (p.x + NODE_W);
}

const SAMPLES: [string, GraphDoc, string][] = [
  ['mini_dense_gqa', denseGqa as unknown as GraphDoc, 'dec_gqa_attn'],
  ['mini_sparse_moe', sparseMoe as unknown as GraphDoc, 'dec_gqa_attn'],
  ['mini_mla_sparse', mlaSparse as unknown as GraphDoc, 'enc_mla_attn'],
];

/** The shape `ParallelismShardingPass` gives a P-D lowering: an ungrouped kv_transfer with a control in-edge. */
function withKvTransfer(g: GraphDoc, source: string, extra: Partial<GraphNode['attributes']> = {}): GraphDoc {
  const kv: GraphNode = {
    node_id: 'pd_kv_transfer',
    op_type: 'kv_transfer',
    inputs: [],
    weights: [],
    outputs: [],
    name: 'pd_kv_transfer',
    attributes: { src_role: 'prefill', dst_role: 'decode', kv_source_nodes: [source], ...extra },
    execution: { sharding: { inserted_by: 'parallelism_sharding_pass' } },
  } as GraphNode;
  return { ...g, nodes: [...g.nodes, kv], edges: [...g.edges, { src: source, dst: 'pd_kv_transfer', edge_kind: 'control' }] };
}

/** A TP all-reduce inserted between two members of a group (grouped derived node). */
function withCollective(g: GraphDoc): GraphDoc {
  const e = g.edges.find((x) => {
    const s = g.nodes.find((n) => n.node_id === x.src);
    const d = g.nodes.find((n) => n.node_id === x.dst);
    return s?.layer_group_id && s.layer_group_id === d?.layer_group_id;
  })!;
  const src = g.nodes.find((n) => n.node_id === e.src)!;
  const id = `${e.src}__tp_all_reduce`;
  const c = {
    node_id: id,
    op_type: 'collective',
    inputs: [],
    weights: [],
    outputs: [],
    name: id,
    layer_group_id: src.layer_group_id,
    attributes: { collective_kind: 'all_reduce', parallelism: 'tp', group_size: 2 },
    execution: { sharding: { inserted_by: 'parallelism_sharding_pass' } },
  } as GraphNode;
  return {
    ...g,
    nodes: [...g.nodes, c],
    edges: [...g.edges.filter((x) => x !== e), { ...e, dst: id }, { ...e, src: id }],
  };
}

const center = (p: XY, h = NODE_H) => ({ x: p.x + NODE_W / 2, y: p.y + h / 2 });
const dist = (a: XY, b: XY) => Math.hypot(a.x - b.x, a.y - b.y);

/** #29 invariants on the lowered view, with derived nodes at their real (taller) height. */
function violations(view: GraphDoc, doc: GraphDoc, pos: Map<string, XY>): string[] {
  const v = foldedView(view, pos, doc);
  const inDoc = new Set(doc.nodes.map((n) => n.node_id));
  const h = (id: string) => (inDoc.has(id) ? NODE_H : DERIVED_H);
  const out: string[] = [];
  const ops = v.nodes.map((n) => ({ id: n.id, g: n.groupId, r: { x: n.position.x, y: n.position.y, width: NODE_W, height: h(n.id) } }));
  const groups = v.groups.map((g) => {
    let height = g.height;
    for (const id of g.memberIds) if (!g.collapsed) height = Math.max(height, pos.get(id)!.y + h(id) + GROUP_PAD - g.position.y);
    return { id: g.id, r: { x: g.position.x, y: g.position.y, width: g.width, height }, head: { x: g.position.x, y: g.position.y, width: g.width, height: GROUP_PAD + GROUP_HEADER - 4 } };
  });
  const hit = (a: R, b: R) => rectsConflict(a, b, 0);
  for (let i = 0; i < ops.length; i++) for (let j = i + 1; j < ops.length; j++) if (hit(ops[i]!.r, ops[j]!.r)) out.push(`op/op ${ops[i]!.id}~${ops[j]!.id}`);
  for (let i = 0; i < groups.length; i++) for (let j = i + 1; j < groups.length; j++) if (hit(groups[i]!.r, groups[j]!.r)) out.push(`group/group ${groups[i]!.id}~${groups[j]!.id}`);
  for (const o of ops)
    for (const g of groups) {
      if (o.g !== g.id && hit(o.r, g.r)) out.push(`op ${o.id} in foreign group ${g.id}`);
      if (hit(o.r, g.head)) out.push(`header ${g.id} covered by ${o.id}`);
    }
  return out;
}

/** Straight segment between two node centres crosses no group box other than `allowed`. */
function segmentCrossesForeignGroup(view: GraphDoc, doc: GraphDoc, pos: Map<string, XY>, a: XY, b: XY, allowed: string | null): string[] {
  const v = foldedView(view, pos, doc);
  const out: string[] = [];
  for (const g of v.groups) {
    if (g.id === allowed) continue;
    const r = { x: g.position.x, y: g.position.y, width: g.width, height: g.height };
    for (let t = 0; t <= 1; t += 1 / 64) {
      const p = { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t };
      if (p.x > r.x && p.x < r.x + r.width && p.y > r.y && p.y < r.y + r.height) {
        out.push(g.id);
        break;
      }
    }
  }
  return out;
}

describe('anchorCandidates', () => {
  it('prefers kv_source_nodes, then in-edge sources, then out-edge targets', () => {
    const g = withKvTransfer(clone(F.sampleGraph.body), 'dec_gqa_attn');
    const kv = g.nodes.find((n) => n.node_id === 'pd_kv_transfer')!;
    expect(anchorCandidates(kv, g)).toEqual(['dec_gqa_attn']);
    const noAttr = { ...kv, attributes: {} };
    const g2 = { ...g, nodes: g.nodes.map((n) => (n.node_id === kv.node_id ? noAttr : n)), edges: [...g.edges, { src: 'pd_kv_transfer', dst: 'lm_head', edge_kind: 'control' }] };
    expect(anchorCandidates(noAttr, g2)).toEqual(['dec_gqa_attn', 'lm_head']);
  });
});

describe('resolvePositions — derived nodes (issue #55)', () => {
  it('recorded lowering: pd_kv_transfer sits beside dec_gqa_attn, outside the group box, level with it', () => {
    const doc = clone(F.sampleGraph.body);
    const lowered = F.lowerDecode.body.graph;
    const pos = resolvePositions(lowered, doc);
    const src = pos.get('dec_gqa_attn')!;
    const kv = pos.get('pd_kv_transfer')!;
    expect(kv.y).toBe(src.y);
    expect(dist(center(kv, DERIVED_H), center(src))).toBeLessThanOrEqual(MAX_ANCHOR_DIST);
    const box = foldedView(lowered, pos, doc).groups.find((g) => g.id === 'decoder_layer')!;
    const outside = kv.x >= box.position.x + box.width || kv.x + NODE_W <= box.position.x;
    expect(outside, 'ungrouped kv_transfer is outside the decoder group box').toBe(true);
    expect(violations(lowered, doc, pos)).toEqual([]);
  });

  it.each(SAMPLES)('%s: kv_transfer is next to its source, edge crosses no foreign group, no overlaps', (_name, g, source) => {
    const doc = clone(g);
    const view = withKvTransfer(clone(g), source);
    const pos = resolvePositions(view, doc);
    const kv = pos.get('pd_kv_transfer')!;
    const src = pos.get(source)!;
    expect(dist(center(kv, DERIVED_H), center(src))).toBeLessThanOrEqual(MAX_ANCHOR_DIST);
    expect(kv.y).toBe(src.y);
    const srcGroup = doc.nodes.find((n) => n.node_id === source)!.layer_group_id ?? null;
    const box = foldedView(view, pos, doc).groups.find((x) => x.id === srcGroup)!;
    const gap = sideGap(kv, { x: box.position.x, y: box.position.y, width: box.width, height: box.height });
    expect(gap, 'right beside the source group box').toBeGreaterThanOrEqual(40);
    expect(gap).toBeLessThanOrEqual(80);
    expect(segmentCrossesForeignGroup(view, doc, pos, center(src), center(kv, DERIVED_H), srcGroup)).toEqual([]);
    expect(violations(view, doc, pos)).toEqual([]);
  });

  it.each(SAMPLES)('%s: an inserted collective stays inline in its group without overlaps', (_name, g, source) => {
    const doc = clone(g);
    const view = withKvTransfer(withCollective(clone(g)), source);
    const pos = resolvePositions(view, doc);
    const c = view.nodes.find((n) => n.op_type === 'collective' && n.execution?.sharding)!;
    const v = foldedView(view, pos, doc);
    expect(v.nodes.find((n) => n.id === c.node_id)!.groupId).toBe(c.layer_group_id);
    const anchor = pos.get(view.edges.find((e) => e.dst === c.node_id)!.src)!;
    expect(pos.get(c.node_id)!.y).toBe(anchor.y);
    expect(violations(view, doc, pos)).toEqual([]);
  });

  it('is pure and deterministic', () => {
    for (const [, g, source] of SAMPLES) {
      const view = withKvTransfer(withCollective(clone(g)), source);
      const doc = clone(g);
      const before = JSON.stringify(view);
      expect([...resolvePositions(view, doc).entries()]).toEqual([...resolvePositions(clone(view), clone(doc)).entries()]);
      expect(JSON.stringify(view)).toBe(before);
    }
  });

  it('follows persisted ui_layout (the derived node moves with its anchor) and Reset layout restores the automatic result', () => {
    const [, g, source] = SAMPLES[1]!;
    const doc = clone(g);
    const view = withKvTransfer(clone(g), source);
    const auto = resolvePositions(view, doc);
    // Move the whole decoder group 600 px right (as a group drag would), then resolve the drop.
    const gid = doc.nodes.find((n) => n.node_id === source)!.layer_group_id!;
    const base = graphPositions(doc);
    const moves = new Map(doc.nodes.filter((n) => n.layer_group_id === gid).map((n) => [n.node_id, { x: base.get(n.node_id)!.x + 600, y: base.get(n.node_id)!.y }]));
    const moved = resolveGraphDrop(moveGraphNodes(doc, moves), moves.keys());
    const after = resolvePositions(withKvTransfer(clone(moved), source), moved);
    expect(after.get(source)).toEqual(graphPositions(moved).get(source));
    expect(dist(center(after.get('pd_kv_transfer')!, DERIVED_H), center(after.get(source)!))).toBeLessThanOrEqual(MAX_ANCHOR_DIST);
    expect(after.get('pd_kv_transfer')).not.toEqual(auto.get('pd_kv_transfer'));
    // Reset layout → exactly the automatic placement again.
    const reset = resetGraphLayout(moved);
    expect([...resolvePositions(withKvTransfer(clone(reset), source), reset).entries()]).toEqual([...auto.entries()]);
  });

  it('a single moved anchor (ungrouped node pinned elsewhere) still gets a free slot next to it', () => {
    const doc = moveGraphNode(clone(sparseMoe as unknown as GraphDoc), 'embed', { x: 2000, y: 60 });
    const view = withKvTransfer(clone(doc), 'embed');
    const pos = resolvePositions(view, doc);
    expect(dist(center(pos.get('pd_kv_transfer')!, DERIVED_H), center(pos.get('embed')!))).toBeLessThanOrEqual(MAX_ANCHOR_DIST);
    expect(violations(view, doc, pos)).toEqual([]);
  });

  it('anchors on the collapsed card when the source group is collapsed', () => {
    const [, g, source] = SAMPLES[1]!;
    const gid = (g.nodes.find((n) => n.node_id === source)!.layer_group_id)!;
    const doc = setGroupCollapsed(clone(g), gid, true);
    const view = withKvTransfer(clone(doc), source);
    const pos = resolvePositions(view, doc);
    const card = foldedView(view, pos, doc).groups.find((x) => x.id === gid)!;
    const kv = pos.get('pd_kv_transfer')!;
    expect(kv.y).toBe(card.position.y);
    expect(sideGap(kv, { x: card.position.x, y: card.position.y, width: card.width, height: card.height })).toBe(40);
    expect(violations(view, doc, pos)).toEqual([]);
  });

  it('a derived node with no positioned anchor falls back to a free row below the graph', () => {
    const doc = clone(F.sampleGraph.body);
    const orphan = { node_id: 'orphan', op_type: 'custom', inputs: [], weights: [], outputs: [] } as unknown as GraphNode;
    const view = { ...doc, nodes: [...doc.nodes, orphan] };
    const pos = resolvePositions(view, doc);
    const maxY = Math.max(...[...graphPositions(doc).values()].map((p) => p.y));
    expect(pos.get('orphan')!.y).toBeGreaterThan(maxY);
    expect(violations(view, doc, pos)).toEqual([]);
  });

  it('the source view is unaffected (no derived nodes)', () => {
    const doc = clone(F.sampleGraph.body);
    expect(resolvePositions(doc, doc)).toBe(graphPositions(doc));
  });
});
