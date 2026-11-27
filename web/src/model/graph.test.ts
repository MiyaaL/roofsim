import { describe, expect, it } from 'vitest';
import { F, clone } from '../test/fixtures';
import { foldedView, graphPositions, insertedBy, insertedExplanation, moveGraphNode, moveGraphNodes, setGroupCollapsed, structureKey, suggestGroupId, supernodeMembers, isSupernode, transferRoles } from './graph';
import { resolvePositions } from './placement';
import type { GraphDoc } from './types';

const graph = (): GraphDoc => clone(F.sampleGraph.body);

describe('folded graph view', () => {
  it('folds by layer_groups with repeat and keeps every node/edge of the sample', () => {
    const g = graph();
    const v = foldedView(g);
    expect(v.groups.map((x) => [x.id, x.repeat, x.memberIds.length])).toEqual([
      ['decoder_layer', 2, 13],
      ['lm_head_group', 1, 2],
    ]);
    expect(v.nodes).toHaveLength(g.nodes.length);
    expect(v.edges).toHaveLength(g.edges.length);
  });

  it('a collapsed group becomes one card and re-targets boundary edges (deduplicated)', () => {
    const g = setGroupCollapsed(graph(), 'decoder_layer', true);
    const v = foldedView(g);
    expect(v.nodes.map((n) => n.id)).toEqual(['embed', 'final_norm', 'lm_head']);
    expect(v.groups.find((x) => x.id === 'decoder_layer')!.collapsed).toBe(true);
    expect(v.edges.map((e) => [e.source, e.target])).toEqual([
      ['embed', 'group:decoder_layer'],
      ['group:decoder_layer', 'final_norm'],
      ['final_norm', 'lm_head'],
    ]);
    expect(setGroupCollapsed(g, 'nope', true)).toBe(g);
  });

  it('auto layout is deterministic and ui_layout positions win', () => {
    const a = graphPositions(graph());
    const b = graphPositions(graph());
    expect([...a.entries()]).toEqual([...b.entries()]);
    const moved = moveGraphNode(graph(), 'embed', { x: -5, y: -7 });
    expect(graphPositions(moved).get('embed')).toEqual({ x: -5, y: -7 });
    expect(moved.nodes[0]!.ui_layout).toEqual({ x: -5, y: -7 });
    const many = moveGraphNodes(graph(), new Map([['lm_head', { x: 1, y: 2 }]]));
    expect(many.nodes.find((n) => n.node_id === 'lm_head')!.ui_layout).toEqual({ x: 1, y: 2 });
  });

  it('structureKey ignores ui_layout only', () => {
    const g = graph();
    expect(structureKey(moveGraphNode(g, 'embed', { x: 1, y: 1 }))).toBe(structureKey(g));
    expect(structureKey(setGroupCollapsed(g, 'decoder_layer', true))).toBe(structureKey(g));
    const g2 = { ...g, model_name: 'other' };
    expect(structureKey(g2)).not.toBe(structureKey(g));
  });

  it('resolvePositions anchors API supernodes on their members and kv_transfer beside its source (#55)', () => {
    const doc = graph();
    const lowered = F.lowerDecode.body.graph;
    const pos = resolvePositions(lowered, doc);
    const docPos = graphPositions(doc);
    const sn = lowered.nodes.find(isSupernode)!;
    const memberYs = supernodeMembers(sn).map((m) => docPos.get(m.node_id)!.y);
    expect(pos.get(sn.node_id)!.y).toBe(Math.min(...memberYs));
    // Not on a row below the graph any more: level with its KV source attention.
    expect(pos.get('pd_kv_transfer')!.y).toBe(docPos.get('dec_gqa_attn')!.y);
    expect(pos.get('embed')).toEqual(docPos.get('embed'));
  });

  it('suggestGroupId is deterministic and unique', () => {
    expect(suggestGroupId(['dec_qkv_proj', 'dec_gqa_attn'], [])).toBe('fuse_qkv_proj_gqa_attn');
    expect(suggestGroupId(['dec_qkv_proj', 'dec_gqa_attn'], ['fuse_qkv_proj_gqa_attn'])).toBe('fuse_qkv_proj_gqa_attn_2');
  });
});

describe('auto-inserted nodes (issue #55)', () => {
  it('insertedBy / transferRoles / insertedExplanation', () => {
    const kv = F.lowerDecode.body.graph.nodes.find((n) => n.node_id === 'pd_kv_transfer')!;
    expect(insertedBy(kv)).toBe('parallelism_sharding_pass');
    expect(transferRoles(kv)).toEqual({ src: 'prefill', dst: 'decode' });
    expect(insertedExplanation(kv)).toBe('Inserted by the sharding pass: KV-cache hand-off from prefill to decode.');
    const coll = { node_id: 'c', op_type: 'collective', inputs: [], weights: [], outputs: [], attributes: { collective_kind: 'all_reduce', parallelism: 'tp', group_size: 2 }, execution: { sharding: { inserted_by: 'parallelism_sharding_pass' } } } as unknown as Parameters<typeof insertedBy>[0];
    expect(insertedExplanation(coll)).toBe('Inserted by the sharding pass: TP all-reduce across 2 ranks; not part of the source graph.');
    const other = { ...coll, op_type: 'custom', execution: { sharding: { inserted_by: 'some_pass' } } };
    expect(insertedExplanation(other)).toBe('Inserted by some_pass; not part of the source graph.');
    const src = F.sampleGraph.body.nodes[0]!;
    expect(insertedBy(src)).toBeUndefined();
    expect(insertedExplanation(src)).toBeUndefined();
  });
});
