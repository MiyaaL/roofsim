import { useStudio } from '../store/context';

/** Error surface for the API error contract: every reported error lands here until dismissed. */
export function Toasts() {
  const toasts = useStudio((s) => s.toasts);
  const dismiss = useStudio((s) => s.dismissToast);
  return (
    <div className="toasts" aria-live="assertive">
      {toasts.map((t) => (
        <div key={t.id} className="toast" role="alert" data-testid="toast">
          <div className="toast-head">
            <strong>{t.title}</strong>
            <span className="toast-meta">
              {t.status ? `HTTP ${t.status}` : ''} {t.type}
            </span>
            <button type="button" className="icon-btn" aria-label={`Dismiss: ${t.title}`} onClick={() => dismiss(t.id)}>
              ×
            </button>
          </div>
          <p className="toast-msg">{t.message}</p>
          {t.details !== undefined && t.details !== null ? (
            <details>
              <summary>details</summary>
              <pre>{JSON.stringify(t.details, null, 2)}</pre>
            </details>
          ) : null}
        </div>
      ))}
    </div>
  );
}
