import { describe, expect, it } from 'vitest';
import { groupedLayout, layerRanks, layeredLayout } from './layout';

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

describe('grouped (compound) layout', () => {
  const opts = { nodeW: 100, nodeH: 50, hGap: 10, vGap: 20, groupPadX: 5, groupTop: 30, groupBottom: 5, blockGap: 40 };
  const ids = ['in', 'g1a', 'g1b', 'g2a', 'out'];
  const edges = [
    { src: 'in', dst: 'g1a' },
    { src: 'g1a', dst: 'g1b' },
    { src: 'g1b', dst: 'g2a' },
    { src: 'g2a', dst: 'out' },
  ];
  const groupOf = new Map<string, string | null>([
    ['in', null],
    ['g1a', 'G1'],
    ['g1b', 'G1'],
    ['g2a', 'G2'],
    ['out', null],
  ]);

  it('stacks blocks so that group padding/header never overlaps a neighbour', () => {
    const p = groupedLayout(ids, edges, groupOf, opts);
    // in: block 0 (height 50); G1 starts 40 below, its first member 30 lower.
    expect(p.get('in')!.y).toBe(0);
    expect(p.get('g1a')!.y).toBe(50 + 40 + 30);
    expect(p.get('g1b')!.y).toBe(p.get('g1a')!.y + 50 + 20);
    // G1 box bottom = g1b + 50 + 5; next block (G2) top = +40; member +30.
    expect(p.get('g2a')!.y).toBe(p.get('g1b')!.y + 50 + 5 + 40 + 30);
    expect(p.get('out')!.y).toBe(p.get('g2a')!.y + 50 + 5 + 40);
  });

  it('is deterministic regardless of edge order and total on cycles/unknown ids', () => {
    const a = groupedLayout(ids, edges, groupOf, opts);
    const b = groupedLayout([...ids], [...edges].reverse(), groupOf, opts);
    expect([...a.entries()]).toEqual([...b.entries()]);
    const c = groupedLayout(['x', 'y'], [{ src: 'x', dst: 'y' }, { src: 'y', dst: 'x' }, { src: 'x', dst: 'ghost' }], new Map(), opts);
    expect(c.size).toBe(2);
    expect(c.get('x')!.y).not.toBe(c.get('y')!.y);
  });

  it('places parallel branches side by side inside a group and centres rows', () => {
    const p = groupedLayout(['a', 'b', 'c'], [{ src: 'a', dst: 'b' }, { src: 'a', dst: 'c' }], new Map([['a', 'G'], ['b', 'G'], ['c', 'G']]), opts);
    expect(p.get('b')!.y).toBe(p.get('c')!.y);
    expect(p.get('c')!.x - p.get('b')!.x).toBe(110);
    expect(p.get('a')!.x).toBe((p.get('b')!.x + p.get('c')!.x) / 2);
  });
});
