import { describe, expect, it } from 'vitest';
import { F, clone } from '../test/fixtures';
import { addRole, bindingNode, parseBindings, removeRole, roleBindingsMap, roleNames, rolesOnNode, setFusionPreset, setRoleAxis, setRoleBindings } from './deployment';

const dep = () => clone(F.sampleDeployment.body);

describe('deployment edits', () => {
  it('setRoleAxis edits one axis and keeps everything else (incl. unknown fields)', () => {
    const d = dep();
    const out = setRoleAxis(d, 'decode', 'ep', 8);
    expect(out.roles.decode!.ep).toBe(8);
    expect(out.roles.decode!.max_running_requests).toBe(256);
    expect(out.roles.prefill).toBe(d.roles.prefill);
    expect(out.kv_cache).toBe(d.kv_cache);
    expect(setRoleAxis(d, 'ghost', 'tp', 2)).toBe(d);
  });

  it('setRoleBindings trims and drops empties', () => {
    const out = setRoleBindings(dep(), 'prefill', [' node-0:0-1 ', '', 'node-1']);
    expect(out.roles.prefill!.node_bindings).toEqual(['node-0:0-1', 'node-1']);
  });

  it('parseBindings keeps GPU lists and splits bindings', () => {
    expect(parseBindings('node-0:0-3 node-1')).toEqual(['node-0:0-3', 'node-1']);
    expect(parseBindings('node-0:0,2,4,node-1:*')).toEqual(['node-0:0,2,4', 'node-1:*']);
    expect(parseBindings('node-0:0-1,4\nnode-2; node-3:7')).toEqual(['node-0:0-1,4', 'node-2', 'node-3:7']);
    expect(parseBindings('  ')).toEqual([]);
  });

  it('addRole / removeRole / roleNames', () => {
    const { dep: d2, name } = addRole(dep(), 'decode');
    expect(name).toBe('decode-1');
    expect(d2.roles[name]).toEqual({ node_bindings: [], tp: 1, dp: 1, ep: 1, pp: 1, cp: 1 });
    expect(roleNames(d2)).toEqual(['prefill', 'decode', 'decode-1']);
    expect(roleNames(removeRole(d2, 'prefill'))).toEqual(['decode', 'decode-1']);
    expect(roleNames(null)).toEqual([]);
  });

  it('setFusionPreset keeps other fusion fields', () => {
    const out = setFusionPreset(dep(), 'none');
    expect(out.fusions).toMatchObject({ preset: 'none', two_batch_overlap: false, custom_fusion_groups: [] });
  });

  it('roleBindingsMap matches the /hardware/routes request used for the recorded fixture', () => {
    const m = roleBindingsMap(dep());
    expect(m).toEqual({ prefill: ['node-0:0-3'], decode: ['node-0:4-7'] });
    expect(Object.keys(F.routes.body.roles)).toEqual(Object.keys(m));
    const d = setRoleBindings(dep(), 'decode', []);
    expect(roleBindingsMap(d)).toEqual({ prefill: ['node-0:0-3'] });
  });

  it('rolesOnNode / bindingNode', () => {
    expect(bindingNode('node-0:0-3')).toBe('node-0');
    expect(bindingNode('node-1')).toBe('node-1');
    expect(rolesOnNode(dep(), 'node-0')).toEqual(['prefill', 'decode']);
    expect(rolesOnNode(dep(), 'gw-0')).toEqual([]);
  });
});
