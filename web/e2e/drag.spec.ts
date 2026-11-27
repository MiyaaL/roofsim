/**
 * Canvas 2 drag / pan / zoom behaviour and Inspector table alignment (issue #51).
 *
 *  - a drag that starts on a group body pans the canvas;
 *  - groups move only by their header, and no drag (group or op) ends overlapping;
 *  - zoom gestures never change a node's flow position;
 *  - "Reset layout" restores the auto-layout exactly and is undoable;
 *  - every Inspector table cell is centred.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, test, type Page, type TestInfo } from '@playwright/test';
import { graphGeometry, graphViolations, inspectorGeometry, loadGraphSample, openStudio, openTab, run, trackErrors, waitForGraph, type Box } from './studio';

const here = path.dirname(fileURLToPath(import.meta.url));
const SAMPLE_GRAPHS = fs
  .readdirSync(path.resolve(here, '../../configs/graphs'))
  .filter((f) => f.endsWith('.simgraph.json'))
  .map((f) => f.replace(/\.simgraph\.json$/, ''))
  .sort();

async function shot(page: Page, info: TestInfo, name: string): Promise<void> {
  const dir = process.env.ROOFSIM_E2E_SHOTS;
  if (!dir) return;
  fs.mkdirSync(dir, { recursive: true });
  await page.screenshot({ path: path.join(dir, `${info.project.name}-${name}.png`) });
}

let errors: string[] = [];
test.beforeEach(({ page }) => {
  errors = trackErrors(page);
});
test.afterEach(async ({ page }) => {
  expect(errors, 'console / page errors').toEqual([]);
  await expect(page.getByTestId('toast'), 'API error toasts').toHaveCount(0);
});

/** Flow-space position (the node's `transform`) of every React Flow node on Canvas 2. */
function flowPositions(page: Page): Promise<Record<string, string>> {
  return page.getByTestId('graph-canvas').evaluate((root) =>
    Object.fromEntries([...root.querySelectorAll<HTMLElement>('.react-flow__node')].map((n) => [n.dataset.id!, n.style.transform])),
  );
}

function viewportTransform(page: Page): Promise<string> {
  return page.getByTestId('graph-canvas').evaluate((root) => root.querySelector<HTMLElement>('.react-flow__viewport')!.style.transform);
}

const centre = (b: Box) => ({ x: b.x + b.width / 2, y: b.y + b.height / 2 });

async function drag(page: Page, from: { x: number; y: number }, to: { x: number; y: number }): Promise<void> {
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  await page.mouse.move(from.x + Math.sign(to.x - from.x) * 4, from.y + Math.sign(to.y - from.y) * 4, { steps: 2 });
  await page.mouse.move(to.x, to.y, { steps: 12 });
  await page.mouse.up();
}

async function openGraph(page: Page, sample: string): Promise<void> {
  await openStudio(page);
  await loadGraphSample(page, sample);
  await openTab(page, /Canvas 2/);
  await waitForGraph(page);
}

/** Fit the whole graph on screen (React Flow's fit-view control). */
async function fitView(page: Page): Promise<void> {
  await page.getByTestId('graph-canvas').getByRole('button', { name: 'Fit View' }).click();
  await waitForGraph(page);
}

/**
 * A point on the empty body of an expanded group box: inside the box, below
 * its header, clear of op nodes and edges (whatever is under it is the pane or
 * the group container itself).
 */
async function emptyGroupBodyPoint(page: Page): Promise<{ x: number; y: number; group: string }> {
  const canvas = (await page.getByTestId('graph-canvas').locator('.react-flow').boundingBox())!;
  const p = await page.getByTestId('graph-canvas').evaluate((root, c) => {
    const ops = [...root.querySelectorAll('[data-testid=graph-node]')].map((e) => e.getBoundingClientRect());
    for (const g of root.querySelectorAll<HTMLElement>('.group-box')) {
      const b = g.getBoundingClientRect();
      const h = g.querySelector('.group-head')!.getBoundingClientRect();
      for (let fy = 0.95; fy > 0.05; fy -= 0.05)
        for (let fx = 0.97; fx > 0.03; fx -= 0.03) {
          const x = b.left + fx * b.width;
          const y = b.top + fy * b.height;
          if (y < h.bottom + 6 || x < c.x + 60 || y < c.y + 10 || x > c.x + c.width - 10 || y > c.y + c.height - 10) continue;
          if (ops.some((o) => x > o.left - 12 && x < o.right + 12 && y > o.top - 12 && y < o.bottom + 12)) continue;
          const el = document.elementFromPoint(x, y);
          if (!el || !root.contains(el) || el.closest('.react-flow__edge, .react-flow__node-op, .react-flow__controls, .react-flow__panel')) continue;
          return { x, y, group: g.dataset.groupId! };
        }
    }
    return null;
  }, canvas);
  expect(p, 'an empty spot on a group body').not.toBeNull();
  return p!;
}

/** Header grab point of a group: right of its title, clear of the collapse button. */
async function headerPoint(page: Page, groupId: string): Promise<{ x: number; y: number }> {
  const head = page.getByTestId('graph-canvas').locator(`[data-testid=layer-group][data-group-id="${groupId}"] .group-head strong`);
  const b = (await head.boundingBox())!;
  return { x: b.x + Math.min(b.width / 2, 20), y: b.y + b.height / 2 };
}

async function expectNoViolations(page: Page, what: string): Promise<void> {
  await waitForGraph(page);
  expect(graphViolations(await graphGeometry(page)), what).toEqual([]);
}

for (const sample of SAMPLE_GRAPHS) {
  test(`drag on a group body pans the canvas — ${sample}`, async ({ page }, info) => {
    await openGraph(page, sample);
    for (const zoomOut of [0, 3]) {
      await page.mouse.move(10, 10);
      if (zoomOut) {
        const c = (await page.getByTestId('graph-canvas').locator('.react-flow').boundingBox())!;
        await page.mouse.move(c.x + c.width / 2, c.y + c.height / 2);
        for (let i = 0; i < zoomOut; i++) await page.mouse.wheel(0, 120);
        await waitForGraph(page);
      }
      const before = await flowPositions(page);
      const vp = await viewportTransform(page);
      const p = await emptyGroupBodyPoint(page);
      await drag(page, p, { x: p.x - 80, y: p.y - 120 });
      await waitForGraph(page);
      expect(await flowPositions(page), `zoom-out ${zoomOut}: drag on ${p.group} body moved nodes`).toEqual(before);
      expect(await viewportTransform(page), `zoom-out ${zoomOut}: the viewport pans`).not.toBe(vp);
    }
    await expect(page.getByRole('button', { name: 'Reset layout' })).toBeDisabled();
    await shot(page, info, `pan-${sample}`);
  });

  test(`group header drags never end overlapping — ${sample}`, async ({ page }, info) => {
    await openGraph(page, sample);
    await fitView(page);
    const geo = await graphGeometry(page);
    const groups = geo.groups.map((g) => g.id);
    expect(groups.length).toBeGreaterThan(1);
    // Drop every group's header onto the middle of the next group, then of the previous one.
    for (const [i, a] of groups.entries()) {
      for (const b of new Set([groups[(i + 1) % groups.length]!, groups[(i + groups.length - 1) % groups.length]!])) {
        if (a === b) continue;
        await fitView(page);
        const target = (await graphGeometry(page)).groups.find((g) => g.id === b)!;
        const before = await flowPositions(page);
        await drag(page, await headerPoint(page, a), centre(target.box));
        await expectNoViolations(page, `${a} dropped onto ${b}`);
        expect(await flowPositions(page), `${a} moved`).not.toEqual(before);
      }
    }
    await shot(page, info, `group-drag-${sample}`);
  });

  test(`op drags never end overlapping — ${sample}`, async ({ page }, info) => {
    await openGraph(page, sample);
    await fitView(page);
    const geo = await graphGeometry(page);
    const grouped = geo.ops.filter((o) => o.group);
    const loose = geo.ops.filter((o) => !o.group);
    // Inside one group: op onto a sibling.
    const g0 = grouped[0]!;
    const sib = grouped.find((o) => o.group === g0.group && o.id !== g0.id);
    const pairs: [string, string][] = [];
    if (sib) pairs.push([g0.id, sib.id]);
    // Across groups / into a group / onto an ungrouped op.
    const other = grouped.find((o) => o.group !== g0.group);
    if (other) pairs.push([g0.id, other.id], [other.id, g0.id]);
    if (loose[0]) pairs.push([loose[0].id, g0.id], [g0.id, loose[0].id]);
    expect(pairs.length).toBeGreaterThan(1);
    for (const [a, b] of pairs) {
      await fitView(page);
      const ops = (await graphGeometry(page)).ops;
      const ra = ops.find((o) => o.id === a)!.box;
      const rb = ops.find((o) => o.id === b)!.box;
      await drag(page, { x: ra.x + 8, y: ra.y + ra.height / 2 }, { x: rb.x + 14, y: rb.y + rb.height / 2 + 3 });
      await expectNoViolations(page, `${a} dropped onto ${b}`);
    }
    // Out of its group, onto the empty area right of the whole graph.
    await fitView(page);
    const all = await graphGeometry(page);
    const ra = all.ops.find((o) => o.id === g0.id)!.box;
    const right = Math.max(...all.groups.map((g) => g.box.x + g.box.width));
    const c = (await page.getByTestId('graph-canvas').locator('.react-flow').boundingBox())!;
    await drag(page, { x: ra.x + 8, y: ra.y + ra.height / 2 }, { x: Math.min(right + 20, c.x + c.width - 30), y: ra.y + ra.height / 2 });
    await expectNoViolations(page, `${g0.id} dragged out of ${g0.group}`);
    await shot(page, info, `op-drag-${sample}`);
  });

  test(`zoom gestures never move nodes — ${sample}`, async ({ page }) => {
    await openGraph(page, sample);
    const before = await flowPositions(page);
    const undo = page.getByRole('button', { name: 'Undo', exact: true });
    const undoBefore = await undo.isEnabled();
    const c = (await page.getByTestId('graph-canvas').locator('.react-flow').boundingBox())!;
    const body = await emptyGroupBodyPoint(page);
    await page.mouse.move(body.x, body.y);
    for (let i = 0; i < 6; i++) await page.mouse.wheel(0, -120);
    for (let i = 0; i < 10; i++) await page.mouse.wheel(0, 120);
    // Pinch-zoom (trackpads send ctrl+wheel).
    await page.mouse.move(c.x + c.width / 2, c.y + c.height / 2);
    await page.keyboard.down('Control');
    for (let i = 0; i < 4; i++) await page.mouse.wheel(0, -60);
    for (let i = 0; i < 4; i++) await page.mouse.wheel(0, 60);
    await page.keyboard.up('Control');
    const controls = page.getByTestId('graph-canvas');
    for (let i = 0; i < 2; i++) await controls.getByRole('button', { name: 'Zoom In' }).click();
    for (let i = 0; i < 4; i++) await controls.getByRole('button', { name: 'Zoom Out' }).click();
    await fitView(page);
    const p = await emptyGroupBodyPoint(page);
    await page.mouse.dblclick(p.x, p.y);
    await page.mouse.dblclick(c.x + 30, c.y + c.height - 30);
    await waitForGraph(page);
    expect(await flowPositions(page)).toEqual(before);
    expect(await undo.isEnabled()).toBe(undoBefore);
    await expect(page.getByRole('button', { name: 'Reset layout' })).toBeDisabled();
  });

  test(`Reset layout restores the auto-layout and is undoable — ${sample}`, async ({ page }, info) => {
    await openGraph(page, sample);
    const auto = await flowPositions(page);
    const reset = page.getByRole('button', { name: 'Reset layout' });
    await expect(reset).toBeDisabled();
    await fitView(page);
    const geo = await graphGeometry(page);
    const [a, b] = geo.groups;
    await drag(page, await headerPoint(page, a!.id), centre(b!.box));
    await expectNoViolations(page, 'after the group drag');
    const op = geo.ops.find((o) => o.group === b!.id)!;
    const cur = (await graphGeometry(page)).ops.find((o) => o.id === op.id)!.box;
    await drag(page, { x: cur.x + 8, y: cur.y + cur.height / 2 }, { x: cur.x + 8 + cur.width / 2, y: cur.y + cur.height / 2 + 30 });
    await expectNoViolations(page, 'after the op drag');
    const moved = await flowPositions(page);
    expect(moved).not.toEqual(auto);
    await expect(reset).toBeEnabled();
    await reset.click();
    await waitForGraph(page);
    expect(await flowPositions(page), 'reset = auto-layout').toEqual(auto);
    await expect(reset).toBeDisabled();
    await shot(page, info, `reset-${sample}`);
    await page.getByRole('button', { name: 'Undo', exact: true }).click();
    await waitForGraph(page);
    expect(await flowPositions(page), 'undo restores the dragged layout').toEqual(moved);
    await expect(reset).toBeEnabled();
    await page.getByRole('button', { name: 'Redo', exact: true }).click();
    await waitForGraph(page);
    expect(await flowPositions(page), 'redo resets again').toEqual(auto);
  });
}

test('a stored overlapping ui_layout loads as is and Reset layout fixes it', async ({ page }) => {
  await openGraph(page, 'mini_sparse_moe');
  // Build an overlapping document from the sample and import it.
  const doc = await page.evaluate(async () => (await (await fetch('/api/v1/samples/graphs/mini_sparse_moe')).json()) as { nodes: { node_id: string; layer_group_id?: string; ui_layout?: unknown }[] });
  const groupsOf = [...new Set(doc.nodes.map((n) => n.layer_group_id).filter(Boolean))];
  expect(groupsOf.length).toBeGreaterThan(1);
  let i = 0;
  for (const n of doc.nodes) n.ui_layout = { x: 60 + (i++ % 3) * 40, y: 60 + (n.layer_group_id === groupsOf[1] ? 20 : 0) };
  const input = page.getByLabel('Import graph JSON file');
  await input.setInputFiles({ name: 'overlap.simgraph.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(doc)) });
  await waitForGraph(page);
  expect(graphViolations(await graphGeometry(page)).length, 'shown as stored (overlapping)').toBeGreaterThan(0);
  await page.getByRole('button', { name: 'Reset layout' }).click();
  await expectNoViolations(page, 'after Reset layout');
});

/** Geometry of the three Inspector tables (simulation / sweep rows and the per-op breakdown). */
function tableAlignment(page: Page, testId: string) {
  return page.getByTestId(testId).evaluate((table) => {
    const content = (el: Element) => {
      const r = document.createRange();
      r.selectNodeContents(el);
      const b = r.getBoundingClientRect();
      return b.left + b.width / 2;
    };
    const misaligned: string[] = [];
    const notCentred: string[] = [];
    const heads = [...table.querySelectorAll('thead th')];
    for (const th of heads) if (getComputedStyle(th).textAlign !== 'center') notCentred.push(`th ${th.textContent}`);
    for (const tr of table.querySelectorAll('tbody tr')) {
      const cells = [...tr.children] as HTMLTableCellElement[];
      if (cells.some((c) => c.colSpan > 1)) continue;
      cells.forEach((td, i) => {
        if (td.dataset.testid === 'bar-cell') return;
        if (getComputedStyle(td).textAlign !== 'center') notCentred.push(`td[${i}] ${td.textContent}`);
        const th = heads[i];
        if (th && Math.abs(content(th) - content(td)) > 1) misaligned.push(`col ${i} (${th.textContent}): head ${content(th).toFixed(1)} vs cell ${content(td).toFixed(1)} "${td.textContent}"`);
      });
    }
    const bars = [...table.querySelectorAll<HTMLElement>('[data-testid=bar-cell]')].map((td) => td.querySelector('svg')!.getBoundingClientRect().left - td.getBoundingClientRect().left);
    return { notCentred, misaligned: misaligned.slice(0, 10), bars, rows: table.querySelectorAll('tbody tr').length };
  });
}

for (const sample of SAMPLE_GRAPHS) {
  test(`Inspector tables are centre-aligned — ${sample}`, async ({ page }, info) => {
    await openStudio(page);
    await loadGraphSample(page, sample);
    await run(page);
    for (const id of ['results-table', 'op-breakdown']) {
      const a = await tableAlignment(page, id);
      expect(a.rows, id).toBeGreaterThan(0);
      expect(a.notCentred, `${id}: cells not centred`).toEqual([]);
      expect(a.misaligned, `${id}: header / cell centres`).toEqual([]);
      // The stacked bar stays left-anchored inside its cell (comparable lengths).
      if (id === 'op-breakdown') {
        expect(a.bars.length).toBeGreaterThan(0);
        for (const off of a.bars) expect(off).toBeLessThanOrEqual(8);
      }
    }
    expect((await inspectorGeometry(page)).overflow).toEqual([]);
    await shot(page, info, `inspector-centred-${sample}`);
    // Sweep table (replaces the simulation rows).
    await page.getByRole('button', { name: 'Run sweep' }).click();
    await expect(page.getByTestId('sweep-counts')).toBeVisible({ timeout: 30_000 });
    await expect(page.getByRole('button', { name: 'Run sweep' })).toBeEnabled();
    const s = await tableAlignment(page, 'results-table');
    expect(s.rows).toBeGreaterThan(1);
    expect(s.notCentred, 'sweep: cells not centred').toEqual([]);
    expect(s.misaligned, 'sweep: header / cell centres').toEqual([]);
    const geo = await inspectorGeometry(page);
    expect(geo.overflow, 'sweep: elements outside their panel').toEqual([]);
    expect(geo.wrapped, 'sweep: wrapped numeric cells').toEqual([]);
    await shot(page, info, `inspector-sweep-${sample}`);
  });
}
