import { describe, expect, it } from 'vitest';
import { F } from '../test/fixtures';
import { emptyPatch, fuseGroup, isPatchEmpty, normalisePatch, restorePresetGroup, unfuseGroup } from './patch';

const GROUP = { group_id: 'qkv_attn', member_node_ids: ['dec_qkv_proj', 'dec_gqa_attn'], fusion_kind: 'compute_hbm' };

describe('graph_patch edits', () => {
  it('fuseGroup reproduces the patch the real /graph/patch/fuse returned', () => {
    expect(fuseGroup(null, GROUP)).toEqual(F.fuse.body.graph_patch);
  });

  it('unfuseGroup on a patch group reproduces the real /graph/patch/unfuse patch', () => {
    expect(unfuseGroup(F.fuse.body.graph_patch, 'qkv_attn')).toEqual(F.unfuse.body.graph_patch);
  });

  it('unfuseGroup on a preset supernode appends to unfuse once', () => {
    const a = unfuseGroup(null, 'dec_grouped_experts__megamoe');
    expect(a.unfuse).toEqual(['dec_grouped_experts__megamoe']);
    expect(unfuseGroup(a, 'dec_grouped_experts__megamoe')).toBe(a);
    expect(restorePresetGroup(a, 'dec_grouped_experts__megamoe').unfuse).toEqual([]);
  });

  it('fusing an id listed in unfuse removes it from unfuse; duplicates throw', () => {
    const p = fuseGroup(unfuseGroup(null, 'x'), { group_id: 'x', member_node_ids: ['a', 'b'] });
    expect(p.unfuse).toEqual([]);
    expect(() => fuseGroup(p, { group_id: 'x', member_node_ids: ['c'] })).toThrow(/already exists/);
  });

  it('drops undefined optionals and keeps unknown patch keys', () => {
    const p = fuseGroup({ ...emptyPatch(), note: 'keep' }, { group_id: 'g', member_node_ids: ['a'], fusion_kind: undefined, comm_sm_fraction: undefined });
    expect(p.fusion_groups[0]).toEqual({ group_id: 'g', member_node_ids: ['a'] });
    expect(p.note).toBe('keep');
  });

  it('isPatchEmpty / normalisePatch', () => {
    expect(isPatchEmpty(null)).toBe(true);
    expect(isPatchEmpty(emptyPatch())).toBe(true);
    expect(isPatchEmpty(F.fuse.body.graph_patch)).toBe(false);
    expect(normalisePatch({ schema_version: '0.1' } as never)).toEqual(emptyPatch());
  });
});
