import { describe, expect, it } from 'vitest';
import { canRedo, canUndo, commit, createHistory, redo, reset, seal, undo } from './history';

describe('history', () => {
  it('undo / redo walk the timeline and a new commit clears the future', () => {
    let h = createHistory(0);
    h = commit(h, 1);
    h = commit(h, 2);
    expect(canUndo(h)).toBe(true);
    h = undo(h);
    expect(h.present).toBe(1);
    expect(canRedo(h)).toBe(true);
    h = redo(h);
    expect(h.present).toBe(2);
    h = undo(undo(h));
    expect(h.present).toBe(0);
    h = commit(h, 5);
    expect(canRedo(h)).toBe(false);
    expect(h.past).toEqual([0]);
  });

  it('undo/redo at the ends are no-ops', () => {
    const h = createHistory('a');
    expect(undo(h)).toBe(h);
    expect(redo(h)).toBe(h);
  });

  it('identical commits are ignored', () => {
    const v = { a: 1 };
    const h = commit(createHistory(v), v);
    expect(h.past).toHaveLength(0);
  });

  it('coalesces commits sharing a key into one undo step until sealed', () => {
    let h = createHistory(0);
    h = commit(h, 1, 'drag');
    h = commit(h, 2, 'drag');
    h = commit(h, 3, 'drag');
    expect(h.past).toEqual([0]);
    h = seal(h);
    h = commit(h, 4, 'drag');
    expect(h.past).toEqual([0, 3]);
    expect(undo(h).present).toBe(3);
    expect(undo(undo(h)).present).toBe(0);
  });

  it('bounds the past and reset clears everything', () => {
    let h = createHistory(0);
    for (let i = 1; i <= 10; i += 1) h = commit(h, i, null, 3);
    expect(h.past).toEqual([7, 8, 9]);
    expect(reset(42)).toEqual({ past: [], present: 42, future: [], lastKey: null });
  });
});
