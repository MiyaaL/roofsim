/**
 * Geometry invariants of the Canvas 2 auto-layout on every bundled sample graph
 * (issue #29): no op/op overlap, no op inside a foreign group box, no
 * group/group overlap, group headers not covered.
 */
import { describe, expect, it } from 'vitest';
import { F, clone } from '../test/fixtures';
import { foldedView, graphPositions, GROUP_HEADER, GROUP_PAD, moveGraphNode, NODE_H, NODE_W, setGroupCollapsed, type FoldedView } from './graph';
import { resolvePositions } from './placement';
import type { GraphDoc } from './types';
import denseGqa from '../../../configs/graphs/mini_dense_gqa.simgraph.json';
import sparseMoe from '../../../configs/graphs/mini_sparse_moe.simgraph.json';
import mlaSparse from '../../../configs/graphs/mini_mla_sparse.simgraph.json';

type Rect = { x: number; y: number; w: number; h: number };
const hit = (a: Rect, b: Rect) => a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;

function violations(v: FoldedView): string[] {
  const out: string[] = [];
  const ops = v.nodes.map((n) => ({ id: n.id, g: n.groupId, r: { x: n.position.x, y: n.position.y, w: NODE_W, h: NODE_H } }));
  const groups = v.groups.map((g) => ({ id: g.id, r: { x: g.position.x, y: g.position.y, w: g.width, h: g.height }, head: { x: g.position.x, y: g.position.y, w: g.width, h: GROUP_PAD + GROUP_HEADER - 4 } }));
  for (let i = 0; i < ops.length; i++) for (let j = i + 1; j < ops.length; j++) if (hit(ops[i]!.r, ops[j]!.r)) out.push(`op/op ${ops[i]!.id}~${ops[j]!.id}`);
  for (let i = 0; i < groups.length; i++) for (let j = i + 1; j < groups.length; j++) if (hit(groups[i]!.r, groups[j]!.r)) out.push(`group/group ${groups[i]!.id}~${groups[j]!.id}`);
  for (const o of ops)
    for (const g of groups) {
      if (o.g !== g.id && hit(o.r, g.r)) out.push(`op-in-foreign-group ${o.id}@${g.id}`);
      if (hit(o.r, g.head)) out.push(`header-covered ${g.id} by ${o.id}`);
    }
  return out;
}

const SAMPLES: [string, GraphDoc][] = [
  ['mini_dense_gqa', denseGqa as unknown as GraphDoc],
  ['mini_sparse_moe', sparseMoe as unknown as GraphDoc],
  ['mini_mla_sparse', mlaSparse as unknown as GraphDoc],
  ['fixture sample_graph', F.sampleGraph.body],
];

describe('group-aware Canvas 2 auto-layout', () => {
  it.each(SAMPLES)('%s: no overlaps, headers visible', (_name, g) => {
    expect(violations(foldedView(clone(g)))).toEqual([]);
  });

  it.each(SAMPLES)('%s: collapsed groups do not overlap anything', (_name, g) => {
    let doc = clone(g);
    for (const lg of doc.layer_groups) doc = setGroupCollapsed(doc, lg.group_id, true);
    const v = foldedView(doc);
    expect(violations(v)).toEqual([]);
    expect(v.groups.every((x) => x.collapsed)).toBe(true);
  });

  it('lowered view (supernodes + API-created kv_transfer) does not overlap', () => {
    const doc = clone(F.sampleGraph.body);
    const lowered = F.lowerDecode.body.graph;
    const v = foldedView(lowered, resolvePositions(lowered, doc), doc);
    expect(v.nodes.some((n) => n.id === 'pd_kv_transfer')).toBe(true);
    expect(violations(v)).toEqual([]);
  });

  it('is deterministic', () => {
    for (const [, g] of SAMPLES) expect([...graphPositions(clone(g)).entries()]).toEqual([...graphPositions(clone(g)).entries()]);
  });

  it('keeps persisted ui_layout positions', () => {
    const g = moveGraphNode(clone(mlaSparse as unknown as GraphDoc), 'dec_mla_attn', { x: 1234, y: -56 });
    const pos = graphPositions(g);
    expect(pos.get('dec_mla_attn')).toEqual({ x: 1234, y: -56 });
    // Other nodes keep their auto position.
    expect(pos.get('embed')).toEqual(graphPositions(clone(mlaSparse as unknown as GraphDoc)).get('embed'));
  });
});

