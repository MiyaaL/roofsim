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

export interface GroupedLayoutOptions {
  nodeW: number;
  nodeH: number;
  /** Horizontal gap between sibling nodes inside a block. */
  hGap?: number;
  /** Vertical gap between node rows inside a group. */
  vGap?: number;
  /** Horizontal padding of a group box around its members. */
  groupPadX?: number;
  /** Space a group box needs above its first member row (padding + header). */
  groupTop?: number;
  /** Space a group box needs below its last member row. */
  groupBottom?: number;
  /** Gap between blocks (groups / ungrouped nodes), both directions. */
  blockGap?: number;
  origin?: XY;
}

interface Block {
  id: string;
  members: string[];
  grouped: boolean;
  width: number;
  height: number;
  /** Member offsets relative to the block's top-left corner. */
  inner: Map<string, XY>;
}

/**
 * Group-aware, deterministic top-to-bottom layout ("compound" layered layout).
 *
 * Every group becomes one rectangular block (its members laid out inside with
 * room for the group box padding and header); every ungrouped node is a block
 * of its own. Blocks are ranked on the block-level graph and placed row by
 * row, so no node can land inside a foreign group box and group boxes never
 * intersect. Rows and the node rows inside a group are centred.
 *
 * `groupOf` maps a node id to its group id (`null`/missing = ungrouped).
 */
export function groupedLayout(
  ids: readonly string[],
  edges: readonly { src: string; dst: string }[],
  groupOf: ReadonlyMap<string, string | null>,
  opts: GroupedLayoutOptions,
): Map<string, XY> {
  const { nodeW, nodeH, hGap = 40, vGap = 40, groupPadX = 28, groupTop = 58, groupBottom = 28, blockGap = 40, origin = { x: 0, y: 0 } } = opts;
  const known = new Set(ids);
  const blockOf = new Map<string, string>();
  const blocks = new Map<string, Block>();
  for (const id of ids) {
    const gid = groupOf.get(id) ?? null;
    const bid = gid === null ? `node:${id}` : `group:${gid}`;
    blockOf.set(id, bid);
    const b = blocks.get(bid);
    if (b) b.members.push(id);
    else blocks.set(bid, { id: bid, members: [id], grouped: gid !== null, width: 0, height: 0, inner: new Map() });
  }

  // 1. Lay out each block's members (rows centred inside the block).
  for (const b of blocks.values()) {
    const mine = new Set(b.members);
    const internal = edges.filter((e) => mine.has(e.src) && mine.has(e.dst));
    const rank = layerRanks(b.members, internal);
    const rows: string[][] = [];
    for (const id of b.members) (rows[rank.get(id)!] ??= []).push(id);
    const dense = rows.filter((r) => r && r.length);
    const rowW = (n: number) => n * nodeW + (n - 1) * hGap;
    const innerW = Math.max(...dense.map((r) => rowW(r.length)));
    const innerH = dense.length * nodeH + (dense.length - 1) * vGap;
    const padX = b.grouped ? groupPadX : 0;
    const top = b.grouped ? groupTop : 0;
    dense.forEach((row, ri) => {
      const x0 = padX + (innerW - rowW(row.length)) / 2;
      row.forEach((id, i) => b.inner.set(id, { x: x0 + i * (nodeW + hGap), y: top + ri * (nodeH + vGap) }));
    });
    b.width = innerW + 2 * padX;
    b.height = innerH + top + (b.grouped ? groupBottom : 0);
  }

  // 2. Rank the blocks on the block-level graph.
  const blockIds = [...blocks.keys()];
  const blockEdges: { src: string; dst: string }[] = [];
  for (const e of edges) {
    if (!known.has(e.src) || !known.has(e.dst)) continue;
    const s = blockOf.get(e.src)!;
    const d = blockOf.get(e.dst)!;
    if (s !== d) blockEdges.push({ src: s, dst: d });
  }
  const brank = layerRanks(blockIds, blockEdges);
  const rows: Block[][] = [];
  for (const bid of blockIds) (rows[brank.get(bid)!] ??= []).push(blocks.get(bid)!);
  const dense = rows.filter((r) => r && r.length);

  // 3. Place block rows top to bottom, each row centred on the widest row.
  const widthOf = (row: Block[]) => row.reduce((w, b) => w + b.width, 0) + (row.length - 1) * blockGap;
  const maxW = Math.max(0, ...dense.map(widthOf));
  const out = new Map<string, XY>();
  let y = origin.y;
  for (const row of dense) {
    let x = origin.x + (maxW - widthOf(row)) / 2;
    for (const b of row) {
      for (const [id, p] of b.inner) out.set(id, { x: Math.round(x + p.x), y: Math.round(y + p.y) });
      x += b.width + blockGap;
    }
    y += Math.max(...row.map((b) => b.height)) + blockGap;
  }
  return out;
}
