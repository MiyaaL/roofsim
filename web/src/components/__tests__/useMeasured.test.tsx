import { describe, expect, it } from 'vitest';
import { act, renderHook } from '@testing-library/react';
import type { Node } from '@xyflow/react';
import { useMeasured } from '../useMeasured';

describe('useMeasured', () => {
  it('re-attaches measured sizes to rebuilt nodes (else React Flow hides them)', () => {
    const { result } = renderHook(() => useMeasured());
    const nodes: Node[] = [
      { id: 'a', position: { x: 0, y: 0 }, data: {} },
      { id: 'b', position: { x: 0, y: 0 }, data: {} },
    ];
    expect(result.current.attach(nodes)).toEqual(nodes);
    act(() => result.current.record([{ type: 'dimensions', id: 'a', dimensions: { width: 10, height: 20 } }, { type: 'select', id: 'b', selected: true }]));
    const rebuilt = result.current.attach(nodes.map((n) => ({ ...n })));
    expect(rebuilt[0]!.measured).toEqual({ width: 10, height: 20 });
    expect(rebuilt[1]!.measured).toBeUndefined();
    const attachBefore = result.current.attach;
    act(() => result.current.record([{ type: 'dimensions', id: 'a', dimensions: { width: 10, height: 20 } }]));
    expect(result.current.attach).toBe(attachBefore); // identical size: no state change
  });
});
