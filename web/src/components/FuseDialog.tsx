import { useEffect, useRef, useState } from 'react';
import { useStudio } from '../store/context';
import { suggestGroupId } from '../model/graph';
import { parseNumber } from '../model/util';

/** Modal form for `/graph/patch/fuse`: group id, fusion_kind, optional comm_sm_fraction. */
export function FuseDialog({ memberIds, existing, onClose }: { memberIds: string[]; existing: string[]; onClose: () => void }) {
  const kinds = useStudio((s) => s.meta?.fusion_kinds ?? []);
  const fuse = useStudio((s) => s.fuse);
  const busy = useStudio((s) => s.fuseBusy);
  const [groupId, setGroupId] = useState(() => suggestGroupId(memberIds, existing));
  const [kind, setKind] = useState('');
  const [frac, setFrac] = useState('');
  const [err, setErr] = useState<string | null>(null);
  const first = useRef<HTMLInputElement>(null);
  useEffect(() => first.current?.focus(), []);
  const submit = async () => {
    const f = frac.trim() === '' ? undefined : parseNumber(frac);
    if (f === null) {
      setErr('comm_sm_fraction must be a number');
      return;
    }
    if (!groupId.trim()) {
      setErr('group_id is required');
      return;
    }
    const ok = await fuse({ group_id: groupId.trim(), member_node_ids: memberIds, fusion_kind: kind || undefined, comm_sm_fraction: f });
    if (ok) onClose();
  };
  return (
    <div className="modal-backdrop" onKeyDown={(e) => e.key === 'Escape' && onClose()}>
      <div className="modal" role="dialog" aria-modal="true" aria-labelledby="fuse-title" data-testid="fuse-dialog">
        <h3 id="fuse-title">Fuse {memberIds.length} nodes</h3>
        <p className="hint">{memberIds.join(', ')}</p>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void submit();
          }}
        >
          <div className="field">
            <label htmlFor="fuse-gid">group_id</label>
            <input id="fuse-gid" ref={first} value={groupId} onChange={(e) => setGroupId(e.target.value)} />
          </div>
          <div className="field">
            <label htmlFor="fuse-kind">fusion_kind</label>
            <select id="fuse-kind" value={kind} onChange={(e) => setKind(e.target.value)}>
              <option value="">(inferred)</option>
              {kinds.map((k) => (
                <option key={k} value={k}>
                  {k}
                </option>
              ))}
            </select>
          </div>
          <div className="field">
            <label htmlFor="fuse-frac">comm_sm_fraction (optional)</label>
            <input id="fuse-frac" inputMode="decimal" value={frac} onChange={(e) => setFrac(e.target.value)} placeholder="0.0 – 0.95" />
          </div>
          {err ? (
            <p className="field-err" role="alert">
              {err}
            </p>
          ) : null}
          <div className="row">
            <button type="submit" className="primary" disabled={busy}>
              {busy ? 'Fusing…' : 'Fuse'}
            </button>
            <button type="button" onClick={onClose}>
              Cancel
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
