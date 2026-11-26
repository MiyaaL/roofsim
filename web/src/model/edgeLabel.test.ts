import { describe, expect, it } from 'vitest';
import { bezierAt, bezierControls, estimateLabelSize, placeLabel, rectsIntersect, type BezierEnds } from './edgeLabel';

// A vertical edge from (100, 0) down to (100, 200), as React Flow draws Bottom -> Top handles.
const down: BezierEnds = { sourceX: 100, sourceY: 0, sourcePosition: 'bottom', targetX: 100, targetY: 200, targetPosition: 'top' };
const size = { width: 40, height: 14 };
const boxAt = (p: { x: number; y: number }) => ({ x: p.x - size.width / 2, y: p.y - size.height / 2, ...size });

describe('edge label placement', () => {
  it('mirrors React Flow bezier control points (t = 0.5 is the default label point)', () => {
    const pts = bezierControls(down);
    expect(pts[1]).toEqual({ x: 100, y: 100 });
    expect(pts[2]).toEqual({ x: 100, y: 100 });
    expect(bezierAt(pts, 0.5)).toEqual({ x: 100, y: 100 });
    expect(bezierAt(pts, 0)).toEqual({ x: 100, y: 0 });
    expect(bezierAt(pts, 1)).toEqual({ x: 100, y: 200 });
  });

  it('keeps the midpoint when nothing is in the way', () => {
    expect(placeLabel(down, size, [])).toEqual({ x: 100, y: 100 });
    expect(placeLabel(down, size, [{ x: 500, y: 0, width: 50, height: 50 }])).toEqual({ x: 100, y: 100 });
  });

  it('moves the label off a group header that covers the midpoint', () => {
    const header = { x: 0, y: 90, width: 300, height: 30 };
    const p = placeLabel(down, size, [header]);
    expect(rectsIntersect(boxAt(p), header)).toBe(false);
    // Closest clear point to the middle, still on the edge.
    expect(p.x).toBeCloseTo(100);
    expect(p.y).toBeGreaterThan(0);
    expect(p.y).toBeLessThan(90);
  });

  it('falls back to the least-overlapping point when no point is clear', () => {
    const wall = { x: 0, y: -100, width: 300, height: 400 };
    const p = placeLabel(down, size, [wall]);
    expect(p.x).toBeCloseTo(100);
  });

  it('is deterministic', () => {
    const obs = [{ x: 0, y: 90, width: 300, height: 30 }];
    expect(placeLabel(down, size, obs)).toEqual(placeLabel(down, size, obs));
  });

  it('estimates a label box that grows with the text', () => {
    const a = estimateLabelSize('hidden', 10);
    const b = estimateLabelSize('attn_reduced', 10);
    expect(b.width).toBeGreaterThan(a.width);
    expect(a.height).toBeGreaterThanOrEqual(14);
  });
});
