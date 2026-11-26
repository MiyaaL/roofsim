import { describe, expect, it } from 'vitest';
import { readableViewport } from './viewport';

const opts = { minZoom: 0.95, maxZoom: 1.25, padding: 24 };

describe('readable initial viewport', () => {
  it('centres a small graph at the max zoom', () => {
    const v = readableViewport({ x: 0, y: 0, width: 200, height: 100 }, 1000, 800, opts);
    expect(v.zoom).toBe(1.25);
    expect(v.x).toBeCloseTo((1000 - 250) / 2);
    expect(v.y).toBeCloseTo((800 - 125) / 2);
  });

  it('never zooms a tall graph below the readability floor and anchors it at the top', () => {
    const v = readableViewport({ x: 60, y: 60, width: 250, height: 3000 }, 1200, 860, opts);
    expect(v.zoom).toBe(0.95);
    // top of the graph lands at the padding
    expect(60 * v.zoom + v.y).toBeCloseTo(24);
    // still centred horizontally (it fits across)
    expect(60 * v.zoom + v.x + (250 * v.zoom) / 2).toBeCloseTo(600);
  });

  it('anchors left when the graph is too wide at the floor', () => {
    const v = readableViewport({ x: -40, y: 0, width: 5000, height: 100 }, 1000, 800, opts);
    expect(v.zoom).toBe(0.95);
    expect(-40 * v.zoom + v.x).toBeCloseTo(24);
  });

  it('fits between the floor and the cap like fitView', () => {
    const v = readableViewport({ x: 0, y: 0, width: 1000, height: 100 }, 1100, 800, opts);
    expect(v.zoom).toBeCloseTo((1100 - 48) / 1000);
  });
});
