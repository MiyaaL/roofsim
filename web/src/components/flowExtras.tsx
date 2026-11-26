/**
 * Shared React Flow pieces for both canvases (issue #31):
 *  - `PlacedLabelEdge`: bezier edge whose label avoids `data.obstacles`
 *    (group headers on Canvas 2) instead of sitting on the curve midpoint;
 *  - `SelfLoopEdge`: a visible, labelled, selectable loop for `src === dst` links;
 *  - `InitialViewport`: a readable first paint (fit, but never below a zoom floor,
 *    anchored at the top-left of the graph when it does not fit).
 */
import { memo, useEffect, useRef } from 'react';
import { BaseEdge, getBezierPath, getNodesBounds, useInternalNode, useNodesInitialized, useReactFlow, useStore, type Edge, type EdgeProps, type Node } from '@xyflow/react';
import { estimateLabelSize, placeLabel, type Rect } from '../model/edgeLabel';
import { readableViewport, type ReadableViewportOptions } from '../model/viewport';

/** React Flow's default edge label font size (`.react-flow__edge-text`). */
export const EDGE_LABEL_PX = 10;

export type PlacedEdgeData = { obstacles: Rect[] };

export const PlacedLabelEdge = memo(function PlacedLabelEdge(props: EdgeProps<Edge<PlacedEdgeData>>) {
  const { sourceX, sourceY, targetX, targetY, sourcePosition, targetPosition, label, data, markerEnd, style, interactionWidth } = props;
  const [path] = getBezierPath({ sourceX, sourceY, sourcePosition, targetX, targetY, targetPosition });
  const text = typeof label === 'string' ? label : '';
  const at = text
    ? placeLabel({ sourceX, sourceY, sourcePosition, targetX, targetY, targetPosition }, estimateLabelSize(text, EDGE_LABEL_PX), data?.obstacles ?? [])
    : { x: (sourceX + targetX) / 2, y: (sourceY + targetY) / 2 };
  return <BaseEdge path={path} labelX={at.x} labelY={at.y} label={label} markerEnd={markerEnd} style={style} interactionWidth={interactionWidth} />;
});

/** How far a self-loop reaches out to the right of its node (flow px). */
export const SELF_LOOP_REACH = 40;

/** Flow-space box occupied by a self-loop and its label, right of `node`. */
export function selfLoopExtent(node: Rect, label: string): Rect {
  const size = estimateLabelSize(label, EDGE_LABEL_PX);
  const top = Math.min(node.y - SELF_LOOP_REACH / 2, node.y + node.height / 2 - size.height / 2);
  return { x: node.x + node.width, y: top, width: SELF_LOOP_REACH + size.width, height: Math.max(node.height + SELF_LOOP_REACH, size.height) };
}

export const SelfLoopEdge = memo(function SelfLoopEdge(props: EdgeProps) {
  const { source, sourceX, sourceY, targetX, targetY, label, markerEnd, style, interactionWidth } = props;
  const node = useInternalNode(source);
  const w = node?.measured.width ?? 0;
  const h = node?.measured.height ?? 0;
  const nx = node?.internals.positionAbsolute.x ?? sourceX - w / 2;
  const ny = node?.internals.positionAbsolute.y ?? targetY;
  const L = SELF_LOOP_REACH;
  const rx = nx + w + L;
  const cy = ny + h / 2;
  // Leave the bottom handle, swing round the right side, re-enter at the top handle.
  const path = `M${sourceX},${sourceY} C${sourceX},${sourceY + L} ${rx},${sourceY + L} ${rx},${cy} C${rx},${targetY - L} ${targetX},${targetY - L} ${targetX},${targetY}`;
  const text = typeof label === 'string' ? label : '';
  const size = estimateLabelSize(text, EDGE_LABEL_PX);
  return (
    <BaseEdge
      path={path}
      labelX={rx + size.width / 2 - 6}
      labelY={cy}
      label={label}
      markerEnd={markerEnd}
      style={style}
      interactionWidth={interactionWidth}
      className="self-loop"
    />
  );
});

/** Readability floor for the first paint: 11 px node meta text renders at ≥ 10 px. */
export const READABLE_VIEWPORT: ReadableViewportOptions = { minZoom: 0.95, maxZoom: 1.25, padding: 24 };

/**
 * Replaces React Flow's `fitView` prop: once every node is measured (and again
 * whenever `fitKey` changes), set a readable viewport over the nodes plus any
 * `extra` boxes (e.g. self-loops drawn outside their node).
 */
export function InitialViewport({
  fitKey,
  extra,
  options = READABLE_VIEWPORT,
}: {
  fitKey: string;
  /** Extra flow-space boxes to include, derived from the measured nodes. */
  extra?: (nodes: Node[]) => readonly Rect[];
  options?: ReadableViewportOptions;
}) {
  const initialized = useNodesInitialized();
  const { getNodes, setViewport } = useReactFlow();
  const width = useStore((s) => s.width);
  const height = useStore((s) => s.height);
  const done = useRef<string | null>(null);
  useEffect(() => {
    if (!initialized || !width || !height || done.current === fitKey) return;
    const nodes = getNodes();
    if (!nodes.length) return;
    let b: Rect = getNodesBounds(nodes);
    for (const r of extra?.(nodes) ?? []) {
      const x = Math.min(b.x, r.x);
      const y = Math.min(b.y, r.y);
      b = { x, y, width: Math.max(b.x + b.width, r.x + r.width) - x, height: Math.max(b.y + b.height, r.y + r.height) - y };
    }
    done.current = fitKey;
    void setViewport(readableViewport(b, width, height, options));
  }, [initialized, width, height, fitKey, extra, options, getNodes, setViewport]);
  return null;
}
