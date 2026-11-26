import { describe, expect, it } from 'vitest';
import { F, clone } from '../test/fixtures';
import {
  addClusterNode,
  addLink,
  addProfile,
  clusterPositions,
  computeNodeInfo,
  findClusterNode,
  findLink,
  moveClusterNode,
  removeClusterNode,
  removeLink,
  updateClusterNode,
  updateLink,
  updateProfile,
} from './hardware';
import type { HardwareDoc } from './types';

const multi = (): HardwareDoc => clone(F.sampleHardwareMulti.body);

describe('hardware edits', () => {
  it('addClusterNode appends a uniquely-named node with default profile and does not mutate input', () => {
    const hw = multi();
    const before = JSON.stringify(hw);
    const out = addClusterNode(hw, { kind: 'compute_node', position: { x: 5, y: 6 } });
    expect(JSON.stringify(hw)).toBe(before);
    expect(out.cluster_nodes).toHaveLength(hw.cluster_nodes.length + 1);
    const n = out.cluster_nodes.at(-1)!;
    expect(n).toEqual({ id: 'node-6', kind: 'compute_node', profile: 'hgx-b300-8gpu', count: 1, ui_layout: { x: 5, y: 6 } });
    const out2 = addClusterNode(out, { kind: 'compute_node', id: 'node-6' });
    expect(out2.cluster_nodes.at(-1)!.id).toBe('node-7');
    const sw = addClusterNode(hw, { kind: 'switch' }).cluster_nodes.at(-1)!;
    expect(sw).toEqual({ id: 'switch-6', kind: 'switch' });
  });

  it('removeClusterNode drops the node and every touching link', () => {
    const hw = multi();
    const out = removeClusterNode(hw, 'switch-roce-0');
    expect(findClusterNode(out, 'switch-roce-0')).toBeUndefined();
    expect(out.cluster_links!.some((l) => l.src === 'switch-roce-0' || l.dst === 'switch-roce-0')).toBe(false);
    expect(out.cluster_links!.map((l) => l.id)).toContain('link-gw-node0');
    expect(removeClusterNode(hw, 'nope')).toBe(hw);
  });

  it('moveClusterNode persists ui_layout and keeps unknown ui_layout keys', () => {
    const hw = multi();
    hw.cluster_nodes[0]!.ui_layout = { x: 1, y: 2, pinned: true };
    const out = moveClusterNode(hw, 'node-0', { x: 10, y: 20 });
    expect(out.cluster_nodes[0]!.ui_layout).toEqual({ x: 10, y: 20, pinned: true });
    expect(out.cluster_nodes[1]).toBe(hw.cluster_nodes[1]); // structural sharing
  });

  it('updateClusterNode edits nested attributes and renames with link rewiring', () => {
    const hw = multi();
    const a = updateClusterNode(hw, 'node-0', ['attributes', 'rack'], 'rack-z');
    expect(a.cluster_nodes[0]!.attributes).toEqual({ roles: ['prefill', 'decode'], rack: 'rack-z' });
    const r = updateClusterNode(hw, 'node-0', ['id'], 'n0');
    expect(findClusterNode(r, 'n0')).toBeDefined();
    expect(findLink(r, 'link-gw-node0')).toMatchObject({ src: 'gw-0', dst: 'n0' });
    expect(findLink(r, 'link-node0-roce0')).toMatchObject({ src: 'n0', dst: 'switch-roce-0' });
    // Renaming onto an existing id is refused.
    expect(updateClusterNode(hw, 'node-0', ['id'], 'node-1')).toBe(hw);
    // undefined deletes the field.
    expect('count' in updateClusterNode(hw, 'node-0', ['count'], undefined).cluster_nodes[0]!).toBe(false);
  });

  it('addLink / updateLink / removeLink', () => {
    const hw = multi();
    const a = addLink(hw, { src: 'node-0', dst: 'node-1' });
    const l = a.cluster_links!.at(-1)!;
    expect(l).toEqual({ id: 'link-node-0-node-1', src: 'node-0', dst: 'node-1', bidirectional: true, fabric_type: 'roce', bandwidth_gbps: 400, latency_us: 5, oversubscription: 1 });
    expect(addLink(hw, { src: 'gw-0', dst: 'node-1' }).cluster_links!.at(-1)!.fabric_type).toBe('ethernet');
    expect(addLink(hw, { src: 'node-0', dst: 'ghost' })).toBe(hw);
    const b = updateLink(a, l.id, ['bandwidth_gbps'], 800);
    expect(findLink(b, l.id)!.bandwidth_gbps).toBe(800);
    expect(updateLink(a, l.id, ['id'], 'link-gw-node0')).toBe(a); // duplicate id refused
    const c = removeLink(b, l.id);
    expect(c.cluster_links).toHaveLength(hw.cluster_links!.length);
    expect(removeLink(c, 'nope')).toBe(c);
  });

  it('profile editors keep sibling fields', () => {
    const hw = multi();
    const out = updateProfile(hw, 'chip_profiles', 'B300', ['hbm', 'capacity_gb'], 192);
    expect(out.chip_profiles!.B300!.hbm).toEqual({ capacity_gb: 192, bandwidth_tbps: 8 });
    expect(out.chip_profiles!.B300!.compute_pflops).toBe(hw.chip_profiles!.B300!.compute_pflops);
    expect(updateProfile(hw, 'chip_profiles', 'nope', ['x'], 1)).toBe(hw);
    const { hw: h2, name } = addProfile(hw, 'node_profiles', 'hgx-b300-8gpu');
    expect(name).toBe('hgx-b300-8gpu-copy');
    expect(h2.node_profiles![name]).toEqual(hw.node_profiles!['hgx-b300-8gpu']);
    expect(h2.node_profiles![name]).not.toBe(hw.node_profiles!['hgx-b300-8gpu']);
  });

  it('computeNodeInfo resolves chip and GPU count via node_profiles', () => {
    const hw = multi();
    expect(computeNodeInfo(hw, hw.cluster_nodes[0]!)).toEqual({ chip: 'B300', gpus: 8 });
  });

  it('clusterPositions uses ui_layout, else a deterministic layered layout', () => {
    const hw = multi();
    const p = clusterPositions(hw);
    expect(p.get('node-0')).toEqual({ x: 160, y: 200 });
    for (const n of hw.cluster_nodes) delete n.ui_layout;
    const a = clusterPositions(hw);
    const b = clusterPositions(clone(hw));
    expect([...a.entries()]).toEqual([...b.entries()]);
    // gw-0 -> node-0 -> switch: three ranks top to bottom.
    expect(a.get('gw-0')!.y).toBeLessThan(a.get('node-0')!.y);
    expect(a.get('node-0')!.y).toBeLessThan(a.get('switch-roce-0')!.y);
  });
});
