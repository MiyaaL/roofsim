/**
 * Unknown-field preservation: a load → edit → export round trip through the
 * model edit functions must leave every field it does not own untouched.
 */
import { describe, expect, it } from 'vitest';
import { F, clone } from '../test/fixtures';
import { addLink, moveClusterNode, removeLink, updateClusterNode, updateLink } from './hardware';
import { setFusionPreset, setRoleAxis, setRoleBindings } from './deployment';
import { moveGraphNode, setGroupCollapsed } from './graph';
import { fuseGroup, unfuseGroup } from './patch';
import { deleteIn, getIn, setIn } from './util';

const exportJson = (d: unknown) => JSON.parse(JSON.stringify(d));

describe('unknown-field preservation', () => {
  it('hardware: unknown top-level, node, link, ui_layout and attributes keys survive', () => {
    const hw = clone(F.sampleHardwareMulti.body);
    hw.x_vendor = { a: [1, 2, { b: null }] };
    hw.cluster_nodes[0]!.x_rack_slot = 7;
    hw.cluster_nodes[0]!.ui_layout = { x: 1, y: 2, collapsed: false, color: 'red' };
    hw.cluster_nodes[0]!.attributes = { ...hw.cluster_nodes[0]!.attributes, nested: { deep: true } };
    hw.cluster_links![0]!.x_cable = 'aoc';
    let out = moveClusterNode(hw, 'node-0', { x: 9, y: 9 });
    out = updateClusterNode(out, 'node-0', ['attributes', 'rack'], 'r9');
    out = updateLink(out, hw.cluster_links![0]!.id, ['latency_us'], 1);
    out = addLink(out, { src: 'node-0', dst: 'node-1' });
    out = removeLink(out, 'link-node-0-node-1');
    const j = exportJson(out);
    expect(j.x_vendor).toEqual({ a: [1, 2, { b: null }] });
    expect(j.cluster_nodes[0].x_rack_slot).toBe(7);
    expect(j.cluster_nodes[0].ui_layout).toEqual({ x: 9, y: 9, collapsed: false, color: 'red' });
    expect(j.cluster_nodes[0].attributes).toEqual({ roles: ['prefill', 'decode'], rack: 'r9', nested: { deep: true } });
    expect(j.cluster_links[0].x_cable).toBe('aoc');
    expect(j.chip_profiles).toEqual(F.sampleHardwareMulti.body.chip_profiles);
  });

  it('graph: unknown fields, attributes and execution survive layout edits', () => {
    const g = clone(F.sampleGraph.body);
    g.x_meta = { origin: 'test' };
    g.nodes[2]!.attributes = { custom: { k: 1 } };
    g.nodes[2]!.x_flag = true;
    g.layer_groups[0]!.x_note = 'n';
    let out = moveGraphNode(g, g.nodes[2]!.node_id, { x: 3, y: 4 });
    out = setGroupCollapsed(out, 'decoder_layer', true);
    out = setGroupCollapsed(out, 'decoder_layer', false);
    const j = exportJson(out);
    expect(j.x_meta).toEqual({ origin: 'test' });
    expect(j.nodes[2].attributes).toEqual({ custom: { k: 1 } });
    expect(j.nodes[2].x_flag).toBe(true);
    expect(j.layer_groups[0].x_note).toBe('n');
    expect(j.layer_groups[0].ui_layout).toEqual({ collapsed: false });
    // Everything except the edited ui_layouts is byte-identical.
    const strip = (x: unknown) => JSON.stringify(x, (k, v) => (k === 'ui_layout' ? undefined : v));
    expect(strip(j)).toBe(strip(g));
  });

  it('deployment and graph_patch: unknown keys survive', () => {
    const d = clone(F.sampleDeployment.body);
    d.x_owner = 'team';
    d.roles.decode!.x_hint = 3;
    let out = setRoleAxis(d, 'decode', 'tp', 2);
    out = setRoleBindings(out, 'decode', ['node-0:4-7']);
    out = setFusionPreset(out, 'none');
    const j = exportJson(out);
    expect(j.x_owner).toBe('team');
    expect(j.roles.decode.x_hint).toBe(3);
    expect(j.kv_cache).toEqual(F.sampleDeployment.body.kv_cache);
    const p = unfuseGroup(fuseGroup({ schema_version: '0.1', fusion_groups: [], unfuse: [], x: 1 }, { group_id: 'g', member_node_ids: ['a'], x_tag: 'y' }), 'zz');
    expect(exportJson(p)).toEqual({ schema_version: '0.1', fusion_groups: [{ group_id: 'g', member_node_ids: ['a'], x_tag: 'y' }], unfuse: ['zz'], x: 1 });
  });

  it('setIn / deleteIn / getIn are immutable and structural', () => {
    const o = { a: { b: [1, { c: 2 }] }, z: { keep: 1 } };
    const s = setIn(o, ['a', 'b', 1, 'c'], 3);
    expect(getIn(s, ['a', 'b', 1, 'c'])).toBe(3);
    expect(o.a.b[1]).toEqual({ c: 2 });
    expect(s.z).toBe(o.z);
    expect(setIn({}, ['x', 'y'], 1)).toEqual({ x: { y: 1 } });
    expect(deleteIn(o, ['a', 'b', 0])).toEqual({ a: { b: [{ c: 2 }] }, z: { keep: 1 } });
    expect(deleteIn(o, ['z', 'keep'])).toEqual({ a: o.a, z: {} });
    expect(deleteIn(o, ['nope', 'x'])).toBe(o);
  });
});
