/** Hand-written SVG charts (no chart library). Colour is never the only channel: every mark has a label/icon. */
import { useMemo } from 'react';
import type { OpRow } from '../api/types';
import { boundMeta, fmtNum, rooflinePoints } from '../model/results';

export function HbmGauge({ peak, capacity, oom }: { peak: number | null; capacity: number | null; oom: boolean | null }) {
  const frac = peak !== null && capacity ? peak / capacity : null;
  const pct = frac === null ? 0 : Math.min(1, frac);
  const state = oom ? 'oom' : frac !== null && frac > 0.9 ? 'warn' : 'ok';
  return (
    <div className={`gauge gauge-${state}`} data-testid="hbm-gauge">
      <div className="gauge-label">
        HBM {fmtNum(peak, 2)} / {fmtNum(capacity, 0)} GB ({frac === null ? '—' : `${(frac * 100).toFixed(1)}%`}) {oom ? <strong className="oom">⚠ OOM</strong> : null}
      </div>
      {/* Percent geometry (no viewBox) so the track stretches to the card width. */}
      <svg width="100%" height="14" role="meter" aria-label="HBM capacity used" aria-valuemin={0} aria-valuemax={capacity ?? 0} aria-valuenow={peak ?? 0} aria-valuetext={oom ? 'out of memory' : undefined}>
        <rect x="0" y="0" width="100%" height="14" rx="3" className="gauge-track" />
        <rect x="0" y="0" width={`${pct * 100}%`} height="14" rx="3" className="gauge-fill" data-testid="hbm-gauge-fill" />
      </svg>
    </div>
  );
}

const PARTS = [
  ['t_compute_ms', 'compute'],
  ['t_hbm_ms', 'hbm'],
  ['t_comm_ms', 'comm'],
  ['t_launch_ms', 'launch'],
] as const;

/** One horizontal stacked bar of the per-bound times of an op (scaled to `max`). */
export function StackedBar({ op, max }: { op: OpRow; max: number }) {
  const W = 120;
  let x = 0;
  return (
    <svg width={W} height="12" viewBox={`0 0 ${W} 12`} role="img" aria-label={PARTS.map(([k, b]) => `${b} ${fmtNum(op[k])} ms`).join(', ')}>
      <rect x="0" y="0" width={W} height="12" className="bar-track" />
      {PARTS.map(([k, b]) => {
        const v = typeof op[k] === 'number' ? (op[k] as number) * (op.repeat || 1) : 0;
        const w = max > 0 ? (v / max) * W : 0;
        const r = <rect key={b} x={x} y="0" width={Math.max(0, w)} height="12" className={`bar bound-${b}`} />;
        x += w;
        return r;
      })}
    </svg>
  );
}

/** Log-log roofline: arithmetic intensity (FLOP/byte) vs achieved TFLOP/s, with compute and HBM ceilings. */
export function Roofline({ ops, peakTflops, hbmTbps, onSelect }: { ops: OpRow[]; peakTflops: number | null; hbmTbps: number | null; onSelect?: (id: string) => void }) {
  const pts = useMemo(() => rooflinePoints(ops), [ops]);
  if (!pts.length) return <p className="empty">No ops with positive arithmetic intensity.</p>;
  // R leaves room for half of the last (centred) x tick label.
  const W = 420, Hh = 260, L = 52, B = 34, T = 10, R = 24;
  const xs = pts.map((p) => p.ai);
  const ys = pts.map((p) => p.tflops);
  const ridge = peakTflops && hbmTbps ? peakTflops / hbmTbps : null;
  const xMin = Math.pow(10, Math.floor(Math.log10(Math.min(...xs, ridge ?? Infinity) / 2)));
  const xMax = Math.pow(10, Math.ceil(Math.log10(Math.max(...xs, ridge ?? 0) * 2)));
  const yMin = Math.pow(10, Math.floor(Math.log10(Math.min(...ys) / 2)));
  const yMax = Math.pow(10, Math.ceil(Math.log10(Math.max(...ys, peakTflops ?? 0) * 1.5)));
  const sx = (v: number) => L + ((Math.log10(v) - Math.log10(xMin)) / (Math.log10(xMax) - Math.log10(xMin))) * (W - L - R);
  const sy = (v: number) => Hh - B - ((Math.log10(v) - Math.log10(yMin)) / (Math.log10(yMax) - Math.log10(yMin))) * (Hh - B - T);
  const clampY = (v: number) => Math.min(Math.max(v, yMin), yMax);
  const xTicks: number[] = [];
  for (let v = xMin; v <= xMax * 1.0001; v *= 10) xTicks.push(v);
  const yTicks: number[] = [];
  for (let v = yMin; v <= yMax * 1.0001; v *= 10) yTicks.push(v);
  // HBM ceiling: tflops = ai * TB/s  (FLOP/B * TB/s = TFLOP/s)
  const hbmLine = hbmTbps ? [xMin, ridge && peakTflops ? Math.min(ridge, xMax) : xMax].map((a) => [sx(a), sy(clampY(a * hbmTbps))]) : null;
  return (
    <svg viewBox={`0 0 ${W} ${Hh}`} width="100%" className="roofline" role="img" aria-label="Roofline: arithmetic intensity versus achieved TFLOP/s" data-testid="roofline">
      {xTicks.map((v) => (
        <g key={`x${v}`}>
          <line x1={sx(v)} x2={sx(v)} y1={T} y2={Hh - B} className="grid" />
          <text x={sx(v)} y={Hh - B + 14} textAnchor="middle" className="tick">{fmtNum(v)}</text>
        </g>
      ))}
      {yTicks.map((v) => (
        <g key={`y${v}`}>
          <line x1={L} x2={W - R} y1={sy(v)} y2={sy(v)} className="grid" />
          <text x={L - 4} y={sy(v) + 3} textAnchor="end" className="tick">{fmtNum(v)}</text>
        </g>
      ))}
      <text x={(W + L) / 2} y={Hh - 4} textAnchor="middle" className="axis-label">arithmetic intensity (FLOP/byte)</text>
      <text x={12} y={(Hh - B) / 2} textAnchor="middle" transform={`rotate(-90 12 ${(Hh - B) / 2})`} className="axis-label">achieved TFLOP/s</text>
      {hbmLine ? <polyline points={hbmLine.map((p) => p.join(',')).join(' ')} className="ceiling ceiling-hbm" data-testid="ceiling-hbm" /> : null}
      {peakTflops ? (
        <>
          <line x1={ridge ? sx(Math.max(ridge, xMin)) : L} x2={W - R} y1={sy(peakTflops)} y2={sy(peakTflops)} className="ceiling ceiling-compute" data-testid="ceiling-compute" />
          <text x={W - R - 2} y={sy(peakTflops) - 4} textAnchor="end" className="ceiling-label">compute peak {fmtNum(peakTflops)} TFLOP/s</text>
        </>
      ) : null}
      {hbmTbps ? <text x={L + 4} y={T + 12} className="ceiling-label">HBM {fmtNum(hbmTbps)} TB/s</text> : null}
      {pts.map((p) => {
        const m = boundMeta(p.bound_type);
        return (
          <g key={p.node_id} className={`pt bound-${p.bound_type}`} transform={`translate(${sx(p.ai)},${sy(p.tflops)})`} onClick={() => onSelect?.(p.node_id)} role="button" tabIndex={0} aria-label={`${p.label}: ${m.label}-bound, AI ${fmtNum(p.ai)}, ${fmtNum(p.tflops)} TFLOP/s`} onKeyDown={(e) => e.key === 'Enter' && onSelect?.(p.node_id)}>
            <title>{`${p.label} (${m.label}) AI=${fmtNum(p.ai)} ${fmtNum(p.tflops)} TFLOP/s`}</title>
            <text textAnchor="middle" dominantBaseline="central" className="pt-icon">{m.icon}</text>
          </g>
        );
      })}
    </svg>
  );
}
