/** Inspector — results of `/simulate` and `/sweep` (summary, HBM, breakdown, roofline, sweep, export). */
import { useMemo, useState } from 'react';
import { useStudio } from '../store/context';
import { boundMeta, fmtNum, opsForRow, sortOps, sweepParams, type OpSortKey, type SweepParamRow } from '../model/results';
import type { SimulateResult, SummaryRow } from '../api/types';
import { Empty, ErrorBox, Loading, Panel } from './common';
import { HbmGauge, Roofline, StackedBar } from './charts';

function Card({ label, value, testId }: { label: string; value: string; testId?: string }) {
  return (
    <div className="card" data-testid={testId}>
      <div className="card-label">{label}</div>
      <div className="card-value">{value}</div>
    </div>
  );
}

function Summary({ row }: { row: SummaryRow }) {
  const b = boundMeta(row.dominant_bottleneck);
  const slo = row.slo_pass === null || row.slo_pass === undefined ? '—' : row.slo_pass ? '✓ pass' : '✗ fail';
  return (
    <div className="cards" data-testid="summary-cards">
      <Card label="step" value={`${fmtNum(row.step_ms)} ms`} testId="card-step" />
      <Card label="bottleneck" value={`${b.icon} ${b.label}`} testId="card-bottleneck" />
      <Card label="tokens/s" value={fmtNum(row.tokens_per_s, 0)} testId="card-tps" />
      <Card label="TTFT" value={row.ttft_ms === null ? '—' : `${fmtNum(row.ttft_ms)} ms`} />
      <Card label="TPOT" value={row.tpot_ms === null ? '—' : `${fmtNum(row.tpot_ms)} ms`} />
      <Card label="SLO" value={slo} />
      <Card label="cost" value={row.cny_per_m_tokens === null ? '—' : `${fmtNum(row.cny_per_m_tokens, 4)} CNY/M tok`} />
    </div>
  );
}

const SORTS: { key: OpSortKey; label: string }[] = [
  { key: 'order', label: '#' },
  { key: 'name', label: 'op' },
  { key: 'bound_type', label: 'bound' },
  { key: 't_total_ms', label: 't_total ms' },
  { key: 't_compute_ms', label: 'compute' },
  { key: 't_hbm_ms', label: 'hbm' },
  { key: 't_comm_ms', label: 'comm' },
];

function Breakdown({ res, row }: { res: SimulateResult; row: SummaryRow }) {
  const [sort, setSort] = useState<{ key: OpSortKey; desc: boolean }>({ key: 't_total_ms', desc: true });
  const select2 = useStudio((s) => s.select2);
  const setGraphView = useStudio((s) => s.setGraphView);
  const setTab = useStudio((s) => s.setTab);
  const setRole = useStudio((s) => s.setRole);
  const currentRole = useStudio((s) => s.role);
  const ops = useMemo(() => sortOps(opsForRow(res, row), sort.key, sort.desc), [res, row, sort]);
  const max = Math.max(0, ...ops.map((o) => (o.t_compute_ms + o.t_hbm_ms + o.t_comm_ms + o.t_launch_ms) * (o.repeat || 1)));
  if (!ops.length) return <Empty>No per-op rows.</Empty>;
  return (
    <table className="grid-table" data-testid="op-breakdown">
      <thead>
        <tr>
          {SORTS.map((s) => (
            <th key={s.key} scope="col" aria-sort={sort.key === s.key ? (sort.desc ? 'descending' : 'ascending') : 'none'}>
              <button type="button" className="link-btn" onClick={() => setSort((p) => ({ key: s.key, desc: p.key === s.key ? !p.desc : s.key !== 'name' && s.key !== 'order' }))}>
                {s.label}
                {sort.key === s.key ? (sort.desc ? ' ↓' : ' ↑') : ''}
              </button>
            </th>
          ))}
          <th scope="col">breakdown</th>
        </tr>
      </thead>
      <tbody>
        {ops.map((o, i) => {
          const b = boundMeta(o.bound_type);
          return (
            <tr key={`${o.node_id}-${i}`} data-testid="op-row" data-node-id={o.node_id}>
              <td>{res.ops.indexOf(o) - res.ops.findIndex((x) => x.scenario === o.scenario && x.role === o.role && x.point_index === o.point_index) + 1}</td>
              <td>
                <button
                  type="button"
                  className="link-btn"
                  onClick={() => {
                    // The ops table reflects the lowered graph of the simulated role.
                    if (o.role && o.role !== currentRole) setRole(o.role);
                    setGraphView(o.n_members > 0 || o.op_type === 'kv_transfer' ? 'lowered' : 'source');
                    select2([o.node_id]);
                    setTab('graph');
                  }}
                >
                  {o.name ?? o.node_id}
                </button>
                {o.repeat > 1 ? <span className="repeat-badge">×{o.repeat}</span> : null}
              </td>
              <td className={`bound-tag bound-${o.bound_type} nowrap`}>
                <span aria-hidden="true">{b.icon}</span> {b.label}
              </td>
              <td className="num">{fmtNum(o.t_total_ms)}</td>
              <td className="num">{fmtNum(o.t_compute_ms)}</td>
              <td className="num">{fmtNum(o.t_hbm_ms)}</td>
              <td className="num">{fmtNum(o.t_comm_ms)}</td>
              <td className="bar-cell" data-testid="bar-cell">
                <StackedBar op={o} max={max} />
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

function RooflinePanel({ res, rowIndex, row }: { res: SimulateResult; rowIndex: number; row: SummaryRow }) {
  const rec = res.records[rowIndex];
  const pf = useMemo(() => rec?.hardware?.compute_pflops ?? {}, [rec]);
  const ops = useMemo(() => opsForRow(res, row), [res, row]);
  const dtypes = useMemo(() => Object.keys(pf), [pf]);
  const common = useMemo(() => {
    const count = new Map<string, number>();
    for (const o of ops) {
      const d = String(o.effective_compute_dtype ?? '');
      if (d in pf) count.set(d, (count.get(d) ?? 0) + o.t_total_ms);
    }
    return [...count.entries()].sort((a, b) => b[1] - a[1])[0]?.[0] ?? dtypes[0] ?? '';
  }, [ops, pf, dtypes]);
  const [dtype, setDtype] = useState<string>('');
  const d = dtype && dtype in pf ? dtype : common;
  const select2 = useStudio((s) => s.select2);
  return (
    <div>
      <label className="inline">
        compute ceiling dtype
        <select value={d} onChange={(e) => setDtype(e.target.value)}>
          {dtypes.map((x) => (
            <option key={x} value={x}>
              {x} ({fmtNum((pf[x] ?? 0) * 1000)} TFLOP/s)
            </option>
          ))}
        </select>
      </label>
      <Roofline ops={ops} peakTflops={pf[d] ? pf[d]! * 1000 : null} hbmTbps={rec?.hardware?.hbm_bandwidth_tbps ?? null} onSelect={(id) => select2([id])} />
    </div>
  );
}

function SweepBuilder() {
  const meta = useStudio((s) => s.meta);
  const runSweep = useStudio((s) => s.runSweep);
  const running = useStudio((s) => s.simulation.status === 'loading');
  const [rows, setRows] = useState<SweepParamRow[]>([{ key: 'batch_size_per_gpu', values: '1, 4, 16' }]);
  const params = sweepParams(rows);
  return (
    <div data-testid="sweep-builder">
      <p className="hint">
        Keys: {(meta?.sweep_scenario_fields ?? []).join(', ')}, roles.&lt;role&gt;.&lt;field&gt;, fusions.&lt;field&gt; or a graph symbol. Values: comma-separated. Max {meta?.max_sweep_points ?? '?'} points.
      </p>
      {rows.map((r, i) => (
        <div className="row" key={i}>
          <input aria-label={`param ${i + 1} key`} value={r.key} list="sweep-keys" onChange={(e) => setRows(rows.map((x, j) => (j === i ? { ...x, key: e.target.value } : x)))} />
          <input aria-label={`param ${i + 1} values`} value={r.values} onChange={(e) => setRows(rows.map((x, j) => (j === i ? { ...x, values: e.target.value } : x)))} />
          <button type="button" className="icon-btn" aria-label={`Remove param ${i + 1}`} onClick={() => setRows(rows.filter((_, j) => j !== i))}>
            ×
          </button>
        </div>
      ))}
      <datalist id="sweep-keys">
        {(meta?.sweep_scenario_fields ?? []).map((k) => (
          <option key={k} value={k} />
        ))}
      </datalist>
      <div className="row">
        <button type="button" onClick={() => setRows([...rows, { key: '', values: '' }])}>
          + param
        </button>
        <button type="button" className="primary" disabled={running || !Object.keys(params).length} onClick={() => void runSweep(params)}>
          Run sweep
        </button>
      </div>
    </div>
  );
}

function RowsTable({ res, rowIndex }: { res: SimulateResult; rowIndex: number }) {
  const setRowIndex = useStudio((s) => s.setRowIndex);
  const paramKeys = [...new Set(res.records.flatMap((r) => Object.keys(r.params ?? {})))];
  return (
    <table className="grid-table" data-testid="results-table">
      <thead>
        <tr>
          <th scope="col">#</th>
          <th scope="col">scenario</th>
          <th scope="col">role</th>
          {paramKeys.map((k) => (
            <th key={k} scope="col">
              {k}
            </th>
          ))}
          <th scope="col">status</th>
          <th scope="col">step ms</th>
          <th scope="col">bottleneck</th>
          <th scope="col">tokens/s</th>
        </tr>
      </thead>
      <tbody>
        {res.summary.map((r, i) => {
          const err = r.status !== 'ok';
          return (
            <tr key={i} className={`${err ? 'row-error' : ''}${i === rowIndex ? ' row-active' : ''}`} data-testid={err ? 'result-row-error' : 'result-row'} aria-selected={i === rowIndex}>
              <td>
                <button type="button" className="link-btn" disabled={err} onClick={() => setRowIndex(i)} aria-label={`Show row ${i + 1}`}>
                  {r.point_index ?? i}
                </button>
              </td>
              <td>{r.scenario}</td>
              <td>{r.role ?? '—'}</td>
              {paramKeys.map((k) => (
                <td key={k}>{String(res.records[i]?.params?.[k] ?? '')}</td>
              ))}
              {err ? (
                <td colSpan={4} className="error-cell" role="note">
                  ✗ error: {r.error}
                </td>
              ) : (
                <>
                  <td>✓ ok</td>
                  <td className="num">{fmtNum(r.step_ms)}</td>
                  <td className="nowrap">
                    {boundMeta(r.dominant_bottleneck).icon} {boundMeta(r.dominant_bottleneck).label}
                  </td>
                  <td className="num">{fmtNum(r.tokens_per_s, 0)}</td>
                </>
              )}
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

/** Inline SVG (font-independent: the ⤓ glyph is missing from many system fonts). */
function DownloadIcon() {
  return (
    <svg className="btn-icon" width="12" height="12" viewBox="0 0 12 12" aria-hidden="true" focusable="false">
      <path d="M6 1v7M3 5l3 3 3-3M1.5 10.5h9" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

function Exports() {
  const formats = useStudio((s) => s.meta?.export_formats ?? ['json', 'csv', 'perfetto', 'xlsx', 'html']);
  const exportResults = useStudio((s) => s.exportResults);
  const has = useStudio((s) => !!s.simulation.request);
  return (
    <div className="row" data-testid="exports">
      {formats.map((f) => (
        <button key={f} type="button" disabled={!has} onClick={() => void exportResults(f)}>
          <DownloadIcon /> {f}
        </button>
      ))}
      {formats.includes('csv') ? (
        <button type="button" disabled={!has} onClick={() => void exportResults('csv', 'summary')}>
          <DownloadIcon /> csv (summary)
        </button>
      ) : null}
    </div>
  );
}

export function Inspector() {
  const sim = useStudio((s) => s.simulation);
  const res = sim.data;
  const row = res?.summary[sim.rowIndex];
  return (
    <div className="inspector" data-testid="inspector">
      <Panel title="Simulation" actions={sim.status === 'loading' ? <Loading label="Running…" /> : null}>
        {sim.status === 'error' ? <ErrorBox>{sim.error}</ErrorBox> : null}
        {!res ? (
          sim.status === 'loading' ? null : <Empty>No results yet — press Run (or build a sweep below).</Empty>
        ) : (
          <>
            {'n_points' in res ? (
              <p data-testid="sweep-counts">
                {String((res as { n_points: number }).n_points)} points · {String((res as { n_ok: number }).n_ok)} ok · {String((res as { n_error: number }).n_error)} error
              </p>
            ) : null}
            <RowsTable res={res} rowIndex={sim.rowIndex} />
          </>
        )}
      </Panel>
      {res && row && row.status === 'ok' ? (
        <>
          <Panel title={`Summary — ${row.scenario} / ${row.role ?? ''}${row.point_index !== null ? ` #${row.point_index}` : ''}`}>
            <Summary row={row} />
            <HbmGauge peak={row.hbm_peak_gb} capacity={row.hbm_capacity_gb} oom={row.oom} />
          </Panel>
          <Panel title="Per-op bound breakdown" className="span-wide" testId="panel-breakdown">
            <Breakdown res={res} row={row} />
          </Panel>
          <Panel title="Roofline">
            <RooflinePanel res={res} rowIndex={sim.rowIndex} row={row} />
          </Panel>
        </>
      ) : null}
      <Panel title="Sweep">
        <SweepBuilder />
      </Panel>
      <Panel title="Export">
        <Exports />
      </Panel>
    </div>
  );
}
