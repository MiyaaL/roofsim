import { describe, expect, it } from 'vitest';
import { layerRanks, layeredLayout } from './layout';

describe('layered layout', () => {
  const ids = ['a', 'b', 'c', 'd', 'e'];
  const edges = [
    { src: 'a', dst: 'b' },
    { src: 'a', dst: 'c' },
    { src: 'b', dst: 'd' },
    { src: 'c', dst: 'd' },
    { src: 'd', dst: 'e' },
    { src: 'a', dst: 'e' },
  ];

  it('ranks by longest path from a source', () => {
    expect(Object.fromEntries(layerRanks(ids, edges))).toEqual({ a: 0, b: 1, c: 1, d: 2, e: 3 });
  });

  it('is deterministic and keeps input order within a rank', () => {
    const p1 = layeredLayout(ids, edges, { rankGap: 100, nodeGap: 50 });
    const p2 = layeredLayout([...ids], [...edges].reverse(), { rankGap: 100, nodeGap: 50 });
    expect([...p1.entries()]).toEqual([...p2.entries()]);
    expect(p1.get('b')).toEqual({ x: 0, y: 100 });
    expect(p1.get('c')).toEqual({ x: 50, y: 100 });
    expect(layeredLayout(ids, edges, { direction: 'LR', rankGap: 10, nodeGap: 1 }).get('c')).toEqual({ x: 10, y: 1 });
  });

  it('is total on cycles, self-loops and dangling edges', () => {
    const r = layerRanks(['x', 'y', 'z'], [
      { src: 'x', dst: 'y' },
      { src: 'y', dst: 'x' },
      { src: 'z', dst: 'z' },
      { src: 'z', dst: 'ghost' },
    ]);
    expect(r.get('z')).toBe(0);
    expect(new Set([r.get('x'), r.get('y')])).toEqual(new Set([1, 2]));
  });
});
