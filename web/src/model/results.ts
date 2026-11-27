/**
 * Pure view helpers over `/simulate` and `/sweep` responses. They only
 * reshape API numbers (no cost computation happens in the Studio).
 */
import type { BoundType, OpResult, OpRow, SimulateResult, SummaryRow, SweepValue } from '../api/types';

export const BOUND_META: Record<BoundType, { label: string; icon: string }> = {
  compute: { label: 'Compute', icon: '▲' },
  hbm: { label: 'HBM', icon: '■' },
  comm: { label: 'Comm', icon: '◆' },
  launch: { label: 'Launch', icon: '●' },
};

export function boundMeta(b: string | null | undefined): { label: string; icon: string } {
  return (b && BOUND_META[b as BoundType]) || { label: b ?? '—', icon: '?' };
}

/** Key joining a summary row / record with its `ops` rows. */
export function rowKey(r: { point_index: number | null; scenario: string; role: string | null }): string {
  return `${r.point_index ?? ''}|${r.scenario}|${r.role ?? ''}`;
}

export function opsForRow(res: SimulateResult, row: SummaryRow): OpRow[] {
  const k = rowKey(row);
  return res.ops.filter((o) => rowKey(o) === k);
}

export interface NodeBound {
  bound_type: string;
  t_total_ms: number;
  /** True when the value comes from a fused supernode's member breakdown. */
  member: boolean;
}

/**
 * `node_id -> bound` for one simulated row: top-level ops from `ops`, plus
 * supernode members from the matching record's `op_results[].members`, so both
 * the source graph (members visible) and the lowered graph (supernodes) colour.
 */
export function nodeBounds(res: SimulateResult, rowIndex: number): Map<string, NodeBound> {
  const out = new Map<string, NodeBound>();
  const row = res.summary[rowIndex];
  if (!row || row.status !== 'ok') return out;
  const rec = res.records[rowIndex];
  const visit = (o: OpResult) => {
    for (const m of o.members ?? []) {
      if (!out.has(m.node_id)) out.set(m.node_id, { bound_type: m.bound_type, t_total_ms: m.t_total_ms, member: true });
      visit(m);
    }
  };
  for (const o of rec?.result?.op_results ?? []) visit(o);
  for (const o of opsForRow(res, row)) out.set(o.node_id, { bound_type: o.bound_type, t_total_ms: o.t_total_ms, member: false });
  return out;
}

export type OpSortKey = 'order' | 'name' | 'bound_type' | 't_total_ms' | 't_compute_ms' | 't_hbm_ms' | 't_comm_ms' | 'arithmetic_intensity';

export function sortOps(ops: readonly OpRow[], key: OpSortKey, desc: boolean): OpRow[] {
  const idx = new Map(ops.map((o, i) => [o, i]));
  const val = (o: OpRow): number | string => {
    if (key === 'order') return idx.get(o)!;
    if (key === 'name') return o.name ?? o.node_id;
    if (key === 'bound_type') return o.bound_type;
    const v = o[key];
    return typeof v === 'number' ? v : -Infinity;
  };
  const sorted = [...ops].sort((a, b) => {
    const va = val(a);
    const vb = val(b);
    const c = typeof va === 'number' && typeof vb === 'number' ? va - vb : String(va).localeCompare(String(vb));
    return c !== 0 ? c : idx.get(a)! - idx.get(b)!; // stable
  });
  return desc ? sorted.reverse() : sorted;
}

export interface RooflinePoint {
  node_id: string;
  label: string;
  ai: number;
  tflops: number;
  bound_type: string;
  dtype: string;
}

/** Ops with a positive arithmetic intensity and achieved throughput (log axes need > 0). */
export function rooflinePoints(ops: readonly OpRow[]): RooflinePoint[] {
  return ops
    .filter((o) => (o.arithmetic_intensity ?? 0) > 0 && (o.achieved_tflops ?? 0) > 0)
    .map((o) => ({
      node_id: o.node_id,
      label: o.name ?? o.node_id,
      ai: o.arithmetic_intensity as number,
      tflops: o.achieved_tflops as number,
      bound_type: o.bound_type,
      dtype: String(o.effective_compute_dtype ?? o.compute_dtype ?? ''),
    }));
}

/** Parse one sweep value list (`1, 4, true, foo`): integers, booleans, else strings. */
export function parseSweepValues(text: string): SweepValue[] {
  return text
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean)
    .map((s) => (/^-?\d+$/.test(s) ? Number(s) : s === 'true' ? true : s === 'false' ? false : s));
}

export interface SweepParamRow {
  key: string;
  values: string;
}

export function sweepParams(rows: readonly SweepParamRow[]): Record<string, SweepValue[]> {
  const out: Record<string, SweepValue[]> = {};
  for (const r of rows) {
    const k = r.key.trim();
    const v = parseSweepValues(r.values);
    if (k && v.length) out[k] = v;
  }
  return out;
}

export function fmtNum(v: unknown, digits = 3): string {
  if (typeof v !== 'number' || !Number.isFinite(v)) return '—';
  const a = Math.abs(v);
  if (a !== 0 && (a >= 1e6 || a < 1e-3)) return v.toExponential(2);
  return v.toLocaleString('en-US', { maximumFractionDigits: digits });
}

/** Role of the simulated row `rowIndex` (`null` when unknown). */
export function rowRole(res: SimulateResult, rowIndex: number): string | null {
  return res.summary[rowIndex]?.role ?? null;
}

/**
 * Short tag for a visible node that has no cost row in the selected step
 * (issue #55), e.g. `pd_kv_transfer` under decode: it is billed on its
 * `src_role` (`billed on prefill`); otherwise `not billed in this step`.
 */
export function unbilledTag(billingRole: string | null | undefined, stepRole: string | null): string {
  return billingRole && billingRole !== stepRole ? `billed on ${billingRole}` : 'not billed in this step';
}
