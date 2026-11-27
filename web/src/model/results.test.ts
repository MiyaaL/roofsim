import { describe, expect, it } from 'vitest';
import { F } from '../test/fixtures';
import { boundMeta, fmtNum, nodeBounds, opsForRow, parseSweepValues, rooflinePoints, rowRole, sortOps, sweepParams, unbilledTag } from './results';

const sim = F.simulate.body;

describe('result helpers', () => {
  it('opsForRow splits ops per summary row', () => {
    const counts = sim.summary.map((r) => opsForRow(sim, r).length);
    expect(counts).toEqual(sim.summary.map((r) => r.n_ops));
    expect(counts.reduce((a, b) => a + b, 0)).toBe(sim.ops.length);
  });

  it('nodeBounds maps top-level ops and supernode members', () => {
    const decode = sim.summary.findIndex((r) => r.role === 'decode');
    const b = nodeBounds(sim, decode);
    const ops = opsForRow(sim, sim.summary[decode]!);
    for (const o of ops) expect(b.get(o.node_id)).toEqual({ bound_type: o.bound_type, t_total_ms: o.t_total_ms, member: false });
    const sn = sim.records[decode]!.result!.op_results.find((o) => o.members.length)!;
    for (const m of sn.members) expect(b.get(m.node_id)).toMatchObject({ bound_type: m.bound_type, member: true });
  });

  it('nodeBounds is empty for error rows', () => {
    const err = F.sweep.body.summary.findIndex((r) => r.status === 'error');
    expect(err).toBeGreaterThanOrEqual(0);
    expect(nodeBounds(F.sweep.body, err).size).toBe(0);
  });

  it('sortOps is stable and sorts numerics / strings in both directions', () => {
    const ops = opsForRow(sim, sim.summary[0]!);
    const d = sortOps(ops, 't_total_ms', true);
    for (let i = 1; i < d.length; i += 1) expect(d[i - 1]!.t_total_ms).toBeGreaterThanOrEqual(d[i]!.t_total_ms);
    expect(sortOps(ops, 'order', false)).toEqual(ops);
    const n = sortOps(ops, 'name', false).map((o) => o.name);
    expect(n).toEqual([...n].sort((a, b) => String(a).localeCompare(String(b))));
  });

  it('rooflinePoints keeps only positive AI and throughput', () => {
    const pts = rooflinePoints(sim.ops);
    expect(pts.length).toBeGreaterThan(0);
    expect(pts.every((p) => p.ai > 0 && p.tflops > 0)).toBe(true);
  });

  it('sweep param parsing follows the CLI grammar (ints, bools, strings)', () => {
    expect(parseSweepValues('1, 4,16')).toEqual([1, 4, 16]);
    expect(parseSweepValues('true,false,foo')).toEqual([true, false, 'foo']);
    expect(sweepParams([{ key: ' batch_size_per_gpu ', values: '1,2' }, { key: '', values: '3' }, { key: 'x', values: '' }])).toEqual({ batch_size_per_gpu: [1, 2] });
    expect(sweepParams([{ key: 'batch_size_per_gpu', values: '1, 16' }, { key: 'roles.decode.ep', values: '4, 3' }])).toEqual(F.sweep.request.params as unknown as Record<string, number[]>);
  });

  it('formatting and bound labels (never colour-only)', () => {
    expect(boundMeta('hbm')).toEqual({ label: 'HBM', icon: '■' });
    expect(boundMeta('weird').label).toBe('weird');
    expect(fmtNum(null)).toBe('—');
    expect(fmtNum(1234.5678)).toBe('1,234.568');
    expect(fmtNum(1e-6)).toBe('1.00e-6');
  });
});

describe('unbilled nodes (issue #55)', () => {
  it('unbilledTag names the billing role, else a generic fallback', () => {
    expect(unbilledTag('prefill', 'decode')).toBe('billed on prefill');
    expect(unbilledTag(null, 'decode')).toBe('not billed in this step');
    expect(unbilledTag('decode', 'decode')).toBe('not billed in this step');
    const sim = F.simulate.body;
    expect(rowRole(sim, sim.summary.findIndex((r) => r.role === 'decode'))).toBe('decode');
    expect(rowRole(sim, 99)).toBeNull();
  });
});
