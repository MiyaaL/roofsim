/**
 * Initial viewport for a canvas (issue #31).
 *
 * Plain `fitView` scales a tall top-to-bottom graph down until it fits, which
 * at ~0.5 zoom renders node text at ~6 px. `readableViewport` fits like
 * `fitView` but never zooms below `minZoom` (text stays readable) nor above
 * `maxZoom`; when the graph does not fit at that zoom it is anchored at its
 * top (and left, if too wide) instead of being centred. Pure and deterministic.
 */
import type { Rect } from './edgeLabel';

export interface Viewport {
  x: number;
  y: number;
  zoom: number;
}

export interface ReadableViewportOptions {
  /** Lowest initial zoom (readability floor). */
  minZoom: number;
  /** Highest initial zoom. */
  maxZoom: number;
  /** Screen-px margin around the graph. */
  padding: number;
}

export function readableViewport(bounds: Rect, width: number, height: number, opts: ReadableViewportOptions): Viewport {
  const { minZoom, maxZoom, padding } = opts;
  const availW = Math.max(1, width - 2 * padding);
  const availH = Math.max(1, height - 2 * padding);
  const fit = Math.min(availW / Math.max(1, bounds.width), availH / Math.max(1, bounds.height));
  const zoom = Math.min(maxZoom, Math.max(minZoom, fit));
  const w = bounds.width * zoom;
  const h = bounds.height * zoom;
  const x = w <= availW ? (width - w) / 2 - bounds.x * zoom : padding - bounds.x * zoom;
  const y = h <= availH ? (height - h) / 2 - bounds.y * zoom : padding - bounds.y * zoom;
  return { x, y, zoom };
}
