/** Small shared, keyboard-accessible UI primitives. */
import { useEffect, useId, useState, type ReactNode } from 'react';
import { leaves, parseInteger, parseNumber, type Path } from '../model/util';

export function Panel({ title, actions, children, className = '', testId }: { title: ReactNode; actions?: ReactNode; children: ReactNode; className?: string; testId?: string }) {
  return (
    <section className={`panel ${className}`} data-testid={testId} aria-label={typeof title === 'string' ? title : undefined}>
      <header className="panel-head">
        <h3>{title}</h3>
        {actions ? <div className="panel-actions">{actions}</div> : null}
      </header>
      <div className="panel-body">{children}</div>
    </section>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <p className="empty" role="status">{children}</p>;
}

export function Loading({ label = 'Loading…' }: { label?: string }) {
  return (
    <p className="loading" role="status" aria-live="polite">
      <span className="spinner" aria-hidden="true" /> {label}
    </p>
  );
}

export function ErrorBox({ children }: { children: ReactNode }) {
  return <div className="error-box" role="alert">{children}</div>;
}

interface FieldProps {
  label: string;
  value: unknown;
  onCommit: (v: unknown) => void;
  kind?: 'number' | 'integer' | 'text';
  disabled?: boolean;
  placeholder?: string;
}

/**
 * Text input committing on blur / Enter (never per keystroke). Numeric fields
 * get a client-side *type-only* check; real validation is `/validate`.
 */
export function Field({ label, value, onCommit, kind = 'text', disabled, placeholder }: FieldProps) {
  const id = useId();
  const shown = value === null || value === undefined ? '' : String(value);
  const [text, setText] = useState(shown);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    setText(shown);
    setErr(null);
  }, [shown]);
  const commit = () => {
    if (text === shown) return;
    if (kind === 'text') {
      onCommit(text);
      return;
    }
    const n = kind === 'integer' ? parseInteger(text) : parseNumber(text);
    if (n === null) {
      setErr(kind === 'integer' ? 'expected an integer' : 'expected a number');
      return;
    }
    setErr(null);
    onCommit(n);
  };
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <input
        id={id}
        value={text}
        disabled={disabled}
        placeholder={placeholder}
        inputMode={kind === 'text' ? undefined : 'decimal'}
        aria-invalid={err ? true : undefined}
        aria-describedby={err ? `${id}-err` : undefined}
        onChange={(e) => setText(e.target.value)}
        onBlur={commit}
        onKeyDown={(e) => {
          if (e.key === 'Enter') commit();
          if (e.key === 'Escape') setText(shown);
        }}
      />
      {err ? (
        <span id={`${id}-err`} className="field-err" role="alert">
          {err}
        </span>
      ) : null}
    </div>
  );
}

export function Select<T extends string>({ label, value, options, onChange, disabled, allowEmpty }: { label: string; value: T | '' | null; options: readonly (T | { value: T; label: string })[]; onChange: (v: T | '') => void; disabled?: boolean; allowEmpty?: string }) {
  const id = useId();
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <select id={id} value={value ?? ''} disabled={disabled} onChange={(e) => onChange(e.target.value as T | '')}>
        {allowEmpty !== undefined ? <option value="">{allowEmpty}</option> : null}
        {options.map((o) => {
          const v = typeof o === 'string' ? o : o.value;
          return (
            <option key={v} value={v}>
              {typeof o === 'string' ? o : o.label}
            </option>
          );
        })}
      </select>
    </div>
  );
}

export function Check({ label, checked, onChange }: { label: string; checked: boolean; onChange: (v: boolean) => void }) {
  const id = useId();
  return (
    <div className="field field-check">
      <input id={id} type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <label htmlFor={id}>{label}</label>
    </div>
  );
}

/**
 * Generic editor over every scalar leaf of an object (profiles, attributes).
 * Numbers stay numbers (type-checked), booleans are checkboxes; unknown
 * nested fields are edited in place and never dropped.
 */
export function LeafEditor({ value, onEdit, skip = [] }: { value: unknown; onEdit: (path: Path, v: unknown) => void; skip?: string[] }) {
  const items = leaves(value).filter((l) => !skip.includes(String(l.path[0])));
  if (!items.length) return <Empty>No scalar fields.</Empty>;
  return (
    <div className="leaf-editor">
      {items.map((l) => {
        const label = l.path.join('.');
        if (typeof l.value === 'boolean') return <Check key={label} label={label} checked={l.value} onChange={(v) => onEdit(l.path, v)} />;
        return (
          <Field
            key={label}
            label={label}
            value={l.value}
            kind={typeof l.value === 'number' ? 'number' : 'text'}
            onCommit={(v) => onEdit(l.path, l.value === null && v === '' ? null : v)}
          />
        );
      })}
    </div>
  );
}

export function Tabs<T extends string>({ tabs, value, onChange, label }: { tabs: readonly { id: T; label: string }[]; value: T; onChange: (t: T) => void; label: string }) {
  return (
    <div role="tablist" aria-label={label} className="tabs">
      {tabs.map((t, i) => (
        <button
          key={t.id}
          role="tab"
          type="button"
          id={`tab-${t.id}`}
          aria-selected={value === t.id}
          aria-controls={`tabpanel-${t.id}`}
          tabIndex={value === t.id ? 0 : -1}
          className={value === t.id ? 'tab active' : 'tab'}
          onClick={() => onChange(t.id)}
          onKeyDown={(e) => {
            if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
              const next = tabs[(i + (e.key === 'ArrowRight' ? 1 : tabs.length - 1)) % tabs.length]!;
              onChange(next.id);
              document.getElementById(`tab-${next.id}`)?.focus();
            }
          }}
        >
          {t.label}
        </button>
      ))}
    </div>
  );
}
