import { describe, expect, it } from 'vitest';
import { F, clone } from '../test/fixtures';
import { foldedView, graphPositions, moveGraphNode, moveGraphNodes, resolvePositions, setGroupCollapsed, structureKey, suggestGroupId, supernodeMembers, isSupernode } from './graph';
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

  it('resolvePositions anchors API supernodes on their members and extra nodes below', () => {
    const doc = graph();
    const lowered = F.lowerDecode.body.graph;
    const pos = resolvePositions(lowered, doc);
    const docPos = graphPositions(doc);
    const sn = lowered.nodes.find(isSupernode)!;
    const memberYs = supernodeMembers(sn).map((m) => docPos.get(m.node_id)!.y);
    expect(pos.get(sn.node_id)!.y).toBe(Math.min(...memberYs));
    const maxDocY = Math.max(...[...docPos.values()].map((p) => p.y));
    expect(pos.get('pd_kv_transfer')!.y).toBeGreaterThan(maxDocY);
    expect(pos.get('embed')).toEqual(docPos.get('embed'));
  });

  it('suggestGroupId is deterministic and unique', () => {
    expect(suggestGroupId(['dec_qkv_proj', 'dec_gqa_attn'], [])).toBe('fuse_qkv_proj_gqa_attn');
    expect(suggestGroupId(['dec_qkv_proj', 'dec_gqa_attn'], ['fuse_qkv_proj_gqa_attn'])).toBe('fuse_qkv_proj_gqa_attn_2');
  });
});
