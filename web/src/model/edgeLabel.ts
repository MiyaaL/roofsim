/**
 * Edge-label placement that avoids obstacles (issue #31).
 *
 * React Flow puts a bezier edge's label at the curve's t = 0.5 point. On
 * Canvas 2 an edge entering a layer group from above has that point right on
 * the group header, so the label hides the group title. `placeLabel` walks the
 * same cubic bezier outwards from t = 0.5 and returns the first point whose
 * label box clears every obstacle (group headers, collapsed group cards, op
 * nodes). Pure and deterministic.
 */
import type { XY } from './layout';

export type Side = 'top' | 'right' | 'bottom' | 'left';

export interface Rect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface BezierEnds {
  sourceX: number;
  sourceY: number;
  sourcePosition: Side;
  targetX: number;
  targetY: number;
  targetPosition: Side;
  curvature?: number;
}

/** Same control-point rule as `@xyflow/system`'s `getBezierPath`. */
function controlOffset(distance: number, curvature: number): number {
  return distance >= 0 ? 0.5 * distance : curvature * 25 * Math.sqrt(-distance);
}

function control(pos: Side, x1: number, y1: number, x2: number, y2: number, c: number): XY {
  switch (pos) {
    case 'left':
      return { x: x1 - controlOffset(x1 - x2, c), y: y1 };
    case 'right':
      return { x: x1 + controlOffset(x2 - x1, c), y: y1 };
    case 'top':
      return { x: x1, y: y1 - controlOffset(y1 - y2, c) };
    case 'bottom':
      return { x: x1, y: y1 + controlOffset(y2 - y1, c) };
  }
}

/** The four control points of the bezier React Flow draws for these ends. */
export function bezierControls(e: BezierEnds): [XY, XY, XY, XY] {
  const c = e.curvature ?? 0.25;
  return [
    { x: e.sourceX, y: e.sourceY },
    control(e.sourcePosition, e.sourceX, e.sourceY, e.targetX, e.targetY, c),
    control(e.targetPosition, e.targetX, e.targetY, e.sourceX, e.sourceY, c),
    { x: e.targetX, y: e.targetY },
  ];
}

export function bezierAt([p0, p1, p2, p3]: readonly [XY, XY, XY, XY], t: number): XY {
  const u = 1 - t;
  const a = u * u * u;
  const b = 3 * u * u * t;
  const c = 3 * u * t * t;
  const d = t * t * t;
  return { x: a * p0.x + b * p1.x + c * p2.x + d * p3.x, y: a * p0.y + b * p1.y + c * p2.y + d * p3.y };
}

export function rectsIntersect(a: Rect, b: Rect): boolean {
  return a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height;
}

/** Conservative size of a React Flow edge label (text + EdgeText's default [2, 4] padding). */
export function estimateLabelSize(label: string, fontPx: number): { width: number; height: number } {
  return { width: Math.ceil(label.length * fontPx * 0.62) + 8 + 4, height: Math.ceil(fontPx * 1.25) + 4 + 2 };
}

/** Sample parameters, ordered by distance from the midpoint (0.5, 0.45, 0.55, …). */
const T_ORDER: readonly number[] = (() => {
  const out = [0.5];
  for (let k = 1; k <= 9; k++) out.push(0.5 - k * 0.05, 0.5 + k * 0.05);
  return out;
})();

/**
 * Centre of the label box: the point on the edge closest to its midpoint whose
 * box (`size`, centred) intersects no obstacle. Falls back to the point with
 * the least overlapping area (never worse than the midpoint).
 */
export function placeLabel(ends: BezierEnds, size: { width: number; height: number }, obstacles: readonly Rect[]): XY {
  const pts = bezierControls(ends);
  let best: XY | null = null;
  let bestArea = Infinity;
  for (const t of T_ORDER) {
    const p = bezierAt(pts, t);
    const box = { x: p.x - size.width / 2, y: p.y - size.height / 2, width: size.width, height: size.height };
    let area = 0;
    for (const o of obstacles) {
      if (!rectsIntersect(box, o)) continue;
      area += (Math.min(box.x + box.width, o.x + o.width) - Math.max(box.x, o.x)) * (Math.min(box.y + box.height, o.y + o.height) - Math.max(box.y, o.y));
    }
    if (area === 0) return p;
    if (area < bestArea) {
      bestArea = area;
      best = p;
    }
  }
  return best ?? bezierAt(pts, 0.5);
}
