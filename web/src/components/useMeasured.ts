import { useCallback, useState } from 'react';
import type { Node, NodeChange } from '@xyflow/react';

type Size = { width: number; height: number };

/**
 * The canvases rebuild React Flow nodes from the documents on every change
 * (controlled flow). React Flow keeps node sizes in `node.measured`; nodes
 * without it are rendered `visibility: hidden` until re-measured — which may
 * never happen when the DOM size is unchanged. This hook records the
 * `dimensions` changes and re-attaches `measured` to rebuilt nodes.
 */
export function useMeasured() {
  const [sizes, setSizes] = useState<ReadonlyMap<string, Size>>(() => new Map());

  const record = useCallback((changes: readonly NodeChange[]) => {
    const dims = changes.filter((c): c is Extract<NodeChange, { type: 'dimensions' }> => c.type === 'dimensions' && !!c.dimensions);
    if (!dims.length) return;
    setSizes((prev) => {
      let next: Map<string, Size> | null = null;
      for (const c of dims) {
        const d = c.dimensions!;
        const p = prev.get(c.id);
        if (p && p.width === d.width && p.height === d.height) continue;
        next ??= new Map(prev);
        next.set(c.id, { width: d.width, height: d.height });
      }
      return next ?? prev;
    });
  }, []);

  const attach = useCallback(
    <N extends Node>(nodes: N[]): N[] =>
      nodes.map((n) => {
        const m = sizes.get(n.id);
        return m ? { ...n, measured: m } : n;
      }),
    [sizes],
  );

  return { record, attach, sizes };
}
