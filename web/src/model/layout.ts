/**
 * Deterministic layered (longest-path, topological) auto-layout.
 *
 * No layout dependency: nodes are ranked by longest path from a source; within
 * a rank they keep their input order. Nodes on cycles (invalid graphs) are
 * appended after the acyclic part so the function is total. The same input
 * always yields the same output.
 */

export interface XY {
  x: number;
  y: number;
}

export interface LayoutOptions {
  /** Distance between ranks. */
  rankGap?: number;
  /** Distance between siblings inside a rank. */
  nodeGap?: number;
  /** 'TB' = ranks go down (y), 'LR' = ranks go right (x). */
  direction?: 'TB' | 'LR';
  origin?: XY;
}

export function layerRanks(ids: readonly string[], edges: readonly { src: string; dst: string }[]): Map<string, number> {
  const known = new Set(ids);
  const order = new Map(ids.map((id, i) => [id, i]));
  const preds = new Map<string, string[]>(ids.map((id) => [id, []]));
  const succs = new Map<string, string[]>(ids.map((id) => [id, []]));
  const indeg = new Map<string, number>(ids.map((id) => [id, 0]));
  for (const e of edges) {
    if (!known.has(e.src) || !known.has(e.dst) || e.src === e.dst) continue;
    succs.get(e.src)!.push(e.dst);
    preds.get(e.dst)!.push(e.src);
    indeg.set(e.dst, indeg.get(e.dst)! + 1);
  }
  const rank = new Map<string, number>();
  // Kahn's algorithm; the ready queue is kept sorted by input order.
  let ready = ids.filter((id) => indeg.get(id) === 0);
  while (ready.length) {
    const next: string[] = [];
    for (const id of ready) {
      const r = Math.max(-1, ...preds.get(id)!.map((p) => rank.get(p) ?? -1)) + 1;
      rank.set(id, r);
      for (const s of succs.get(id)!) {
        indeg.set(s, indeg.get(s)! - 1);
        if (indeg.get(s) === 0) next.push(s);
      }
    }
    ready = next.sort((a, b) => order.get(a)! - order.get(b)!);
  }
  let maxRank = Math.max(-1, ...rank.values());
  for (const id of ids) {
    if (!rank.has(id)) rank.set(id, ++maxRank); // cycle members, deterministic
  }
  return rank;
}

export function layeredLayout(
  ids: readonly string[],
  edges: readonly { src: string; dst: string }[],
  opts: LayoutOptions = {},
): Map<string, XY> {
  const { rankGap = 110, nodeGap = 220, direction = 'TB', origin = { x: 0, y: 0 } } = opts;
  const rank = layerRanks(ids, edges);
  const slot = new Map<number, number>();
  const out = new Map<string, XY>();
  for (const id of ids) {
    const r = rank.get(id)!;
    const s = slot.get(r) ?? 0;
    slot.set(r, s + 1);
    const along = r * rankGap;
    const across = s * nodeGap;
    out.set(id, direction === 'TB' ? { x: origin.x + across, y: origin.y + along } : { x: origin.x + along, y: origin.y + across });
  }
  return out;
}
