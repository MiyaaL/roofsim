import { useRef, useState } from 'react';
import { useStudio, useDocs } from '../store/context';
import { DOC_KINDS, SAMPLE_KIND, type DocKind } from '../model/types';
import { roleNames } from '../model/deployment';
import { H_canRedo, H_canUndo } from './historyHelpers';
import type { CostMode } from '../api/types';

const DOC_LABEL: Record<DocKind, string> = {
  graph: 'graph',
  hardware: 'hardware',
  deployment: 'deployment',
  workload: 'workload',
  graph_patch: 'graph_patch',
};

function SampleMenu() {
  const samples = useStudio((s) => s.samples);
  const loadSample = useStudio((s) => s.loadSample);
  const [open, setOpen] = useState(false);
  if (!samples) return null;
  return (
    <div className="menu">
      <button type="button" aria-haspopup="true" aria-expanded={open} onClick={() => setOpen((o) => !o)}>
        Samples ▾
      </button>
      {open ? (
        <div className="menu-pop" role="menu" aria-label="Load sample">
          {(Object.keys(SAMPLE_KIND) as DocKind[]).map((kind) => (
            <div key={kind} className="menu-group">
              <div className="menu-title">{DOC_LABEL[kind]}</div>
              {(samples.samples[SAMPLE_KIND[kind]!] ?? []).map((s) => (
                <button
                  key={s.name}
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setOpen(false);
                    void loadSample(kind, s.name);
                  }}
                >
                  {s.name}
                </button>
              ))}
            </div>
          ))}
        </div>
      ) : null}
    </div>
  );
}

function FileMenu() {
  const docs = useDocs();
  const importDocument = useStudio((s) => s.importDocument);
  const exportDocument = useStudio((s) => s.exportDocument);
  const [open, setOpen] = useState(false);
  const inputs = useRef<Partial<Record<DocKind, HTMLInputElement | null>>>({});
  return (
    <div className="menu">
      <button type="button" aria-haspopup="true" aria-expanded={open} onClick={() => setOpen((o) => !o)}>
        Documents ▾
      </button>
      <div className="menu-pop" role="menu" aria-label="Import / export documents" hidden={!open}>
        {DOC_KINDS.map((k) => (
          <div key={k} className="menu-row">
            <span className="menu-title">{DOC_LABEL[k]}</span>
            <button type="button" role="menuitem" onClick={() => inputs.current[k]?.click()}>
              Import
            </button>
            <button type="button" role="menuitem" disabled={!docs[k]} onClick={() => exportDocument(k)}>
              Export
            </button>
            <input
              ref={(el) => {
                inputs.current[k] = el;
              }}
              type="file"
              accept="application/json,.json"
              hidden
              aria-label={`Import ${DOC_LABEL[k]} JSON file`}
              onChange={(e) => {
                const f = e.target.files?.[0];
                e.target.value = '';
                if (f) void f.text().then((t) => importDocument(k, t));
              }}
            />
          </div>
        ))}
      </div>
    </div>
  );
}

export function TopBar() {
  const docs = useDocs();
  const s = useStudio((st) => st);
  const scenarios = (docs.workload?.scenarios ?? []).map((x) => x.name);
  const roles = roleNames(docs.deployment);
  const running = s.simulation.status === 'loading';
  const val = s.validation;
  const invalid = DOC_KINDS.filter((k) => val[k] && !val[k]!.valid);
  const validCount = DOC_KINDS.filter((k) => val[k]?.valid).length;
  const ready = !!(docs.graph && docs.hardware && docs.deployment && docs.workload);
  return (
    <header className="topbar" role="banner">
      <h1 className="brand">RoofSim Studio</h1>
      <nav className="toolbar" aria-label="Main toolbar">
        <SampleMenu />
        <FileMenu />
        <button type="button" onClick={() => s.undo()} disabled={!H_canUndo(s.history)} aria-keyshortcuts="Control+Z" title="Undo (Ctrl+Z)">
          Undo
        </button>
        <button type="button" onClick={() => s.redo()} disabled={!H_canRedo(s.history)} aria-keyshortcuts="Control+Shift+Z" title="Redo (Ctrl+Shift+Z)">
          Redo
        </button>
        <span className="sep" />
        <button type="button" onClick={() => void s.validateAll()} disabled={val.status === 'loading'}>
          {val.status === 'loading' ? 'Validating…' : 'Validate'}
        </button>
        {val.status === 'done' ? (
          <span className={invalid.length ? 'badge bad' : 'badge ok'} role="status" data-testid="validation-status">
            {invalid.length ? `✗ invalid: ${invalid.join(', ')}` : `✓ ${validCount} valid`}
          </span>
        ) : null}
        <label className="inline">
          Cost mode
          <select value={s.costMode} onChange={(e) => s.setCostMode(e.target.value as CostMode)}>
            {(s.meta?.cost_modes ?? ['roofline_ideal', 'calibrated']).map((m) => (
              <option key={m} value={m}>
                {m === 'roofline_ideal' ? 'ideal' : m}
              </option>
            ))}
          </select>
        </label>
        <label className="inline">
          Scenario
          <select value={s.scenario ?? ''} onChange={(e) => s.setScenario(e.target.value || null)}>
            <option value="">all scenarios</option>
            {scenarios.map((x) => (
              <option key={x} value={x}>
                {x}
              </option>
            ))}
          </select>
        </label>
        <label className="inline">
          Role
          <select value={s.role ?? ''} onChange={(e) => s.setRole(e.target.value || null)} disabled={!roles.length}>
            {roles.map((x) => (
              <option key={x} value={x}>
                {x}
              </option>
            ))}
          </select>
        </label>
        <span className="sep" />
        {running ? (
          <button type="button" className="danger" onClick={() => s.cancelSimulation()}>
            Cancel run
          </button>
        ) : (
          <button type="button" className="primary" onClick={() => void s.runSimulation()} disabled={!ready}>
            Run
          </button>
        )}
        <button type="button" className="icon-btn" aria-label={`Switch to ${s.theme === 'dark' ? 'light' : 'dark'} theme`} onClick={() => s.setTheme(s.theme === 'dark' ? 'light' : 'dark')}>
          {s.theme === 'dark' ? '☀' : '☾'}
        </button>
      </nav>
      {invalid.length ? (
        <div className="validation-errors" role="alert">
          {invalid.map((k) => (
            <details key={k}>
              <summary>
                {k}: {val[k]!.errors.length} error(s)
              </summary>
              <ul>
                {val[k]!.errors.map((e, i) => (
                  <li key={i}>{e}</li>
                ))}
              </ul>
            </details>
          ))}
        </div>
      ) : null}
    </header>
  );
}
