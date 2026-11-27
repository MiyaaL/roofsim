/**
 * Studio layout geometry in a real browser (issue #29). jsdom performs no
 * layout, so these assertions can only be made here.
 *
 * Set ROOFSIM_E2E_SHOTS=<dir> to also save a screenshot of every tab.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { expect, test, type Page, type TestInfo } from '@playwright/test';
import { expandedGroupTitles, graphGeometry, graphViolations, inspectorGeometry, intersects, labelGeometry, loadGraphSample, minRenderedFontPx, openStudio, openTab, panelGeometry, revealInCanvas, run, setGroupCollapsed, trackErrors, waitForFlow, waitForGraph } from './studio';

const here = path.dirname(fileURLToPath(import.meta.url));
/** Every bundled sample graph (the same directory `/api/v1/samples` lists). */
const SAMPLE_GRAPHS = fs
  .readdirSync(path.resolve(here, '../../configs/graphs'))
  .filter((f) => f.endsWith('.simgraph.json'))
  .map((f) => f.replace(/\.simgraph\.json$/, ''))
  .sort();

const TABS = [
  { name: /Canvas 1/, panel: 'tabpanel-cluster', canvas: true },
  { name: /Canvas 2/, panel: 'tabpanel-graph', canvas: true },
  { name: /Inspector/, panel: 'tabpanel-inspector', canvas: false },
] as const;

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

test('sample list matches the bundled graphs', async ({ request }) => {
  const res = await request.get('/api/v1/samples');
  const body = (await res.json()) as { samples: { graphs: { name: string }[] } };
  expect(body.samples.graphs.map((g) => g.name).sort()).toEqual(SAMPLE_GRAPHS);
});

test('only the active tab panel is laid out; canvas tabs never scroll', async ({ page }, info) => {
  await openStudio(page);
  await run(page);
  for (const tab of TABS) {
    await openTab(page, tab.name);
    if (tab.panel === 'tabpanel-graph') await waitForGraph(page);
    const g = await panelGeometry(page);
    for (const p of g.panels) {
      if (p.id === tab.panel) {
        expect(p.hidden).toBe(false);
        expect(Math.abs(p.top - g.tabsBottom), `${p.id} starts right under the tab bar`).toBeLessThanOrEqual(1);
        expect(p.height).toBeGreaterThan(200);
      } else {
        expect(p.hidden).toBe(true);
        expect({ id: p.id, width: p.width, height: p.height }).toEqual({ id: p.id, width: 0, height: 0 });
      }
    }
    // The Inspector scrolls inside its own panel, so `.main` never scrolls on any tab.
    expect(g.main.scrollHeight, `.main scrollHeight on ${tab.panel}`).toBe(g.main.clientHeight);
    await shot(page, info, `tab-${tab.panel}`);
  }
});

for (const sample of SAMPLE_GRAPHS) {
  test(`Canvas 2 has no overlaps — ${sample}`, async ({ page }, info) => {
    await openStudio(page);
    await loadGraphSample(page, sample);
    await run(page);
    await openTab(page, /Canvas 2/);

    // Source view.
    await waitForGraph(page);
    let geo = await graphGeometry(page);
    expect(geo.ops.length).toBeGreaterThan(3);
    expect(geo.groups.length).toBeGreaterThan(0);
    expect(graphViolations(geo), 'source view').toEqual([]);
    await shot(page, info, `graph-${sample}-source`);

    // Every group collapsed, one at a time: each click waits for its own group's button to
    // flip before the next one (issue #53), and groups are addressed by title, not position.
    const nGroups = geo.groups.length;
    const titles = await expandedGroupTitles(page);
    expect(titles, 'one Collapse button per group').toHaveLength(nGroups);
    for (const t of titles) await setGroupCollapsed(page, t, true);
    await expect(page.getByRole('button', { name: /^Expand / })).toHaveCount(nGroups);
    await expect(page.getByRole('button', { name: /^Collapse / })).toHaveCount(0);
    await waitForGraph(page);
    geo = await graphGeometry(page);
    expect(geo.groups.every((g) => g.collapsed)).toBe(true);
    expect(graphViolations(geo), 'collapsed groups').toEqual([]);
    for (const t of titles) await setGroupCollapsed(page, t, false);
    await expect(page.getByRole('button', { name: /^Collapse / })).toHaveCount(nGroups);
    await expect(page.getByRole('button', { name: /^Expand / })).toHaveCount(0);

    // Lowered view (supernodes, API-created kv_transfer).
    await page.getByRole('radio', { name: /Lowered/ }).click();
    await expect(page.getByText('Lowering graph…')).toHaveCount(0);
    await waitForGraph(page);
    geo = await graphGeometry(page);
    expect(geo.ops.length).toBeGreaterThan(3);
    expect(graphViolations(geo), 'lowered view').toEqual([]);
    await shot(page, info, `graph-${sample}-lowered`);
  });

  test(`Inspector fits its panels — ${sample}`, async ({ page }, info) => {
    await openStudio(page);
    await loadGraphSample(page, sample);
    await run(page);
    await openTab(page, /Inspector/);
    await expect(page.getByTestId('op-breakdown')).toBeVisible();
    // Check every simulated row (prefill / decode have different op tables).
    const rows = await page.getByTestId('result-row').count();
    for (let i = 0; i < rows; i++) {
      const show = page.getByRole('button', { name: `Show row ${i + 1}`, exact: true });
      await show.click();
      // Wait for the row switch to render before reading geometry (issue #53).
      await expect(page.locator('tr', { has: show })).toHaveAttribute('aria-selected', 'true');
      await expect(page.getByTestId('op-breakdown')).toBeVisible();
      const geo = await inspectorGeometry(page);
      expect(geo.overflow, 'elements drawn outside their panel').toEqual([]);
      expect(geo.bars.length).toBeGreaterThan(0);
      for (const b of geo.bars) {
        expect(b.left).toBeGreaterThanOrEqual(b.cellLeft - 0.5);
        expect(b.right).toBeLessThanOrEqual(b.cellRight + 0.5);
      }
      expect(geo.wrapped, 'wrapped numeric / bound cells').toEqual([]);
      // At >= 1280 px the full breakdown table (incl. the bar) fits without scrolling.
      const breakdown = geo.bodies.find((b) => b.title === 'Per-op bound breakdown')!;
      expect(breakdown.scrollWidth, 'breakdown needs horizontal scrolling').toBeLessThanOrEqual(breakdown.clientWidth);
      expect(geo.gauge).not.toBeNull();
      expect(Math.abs(geo.gauge!.svg - geo.gauge!.container), 'gauge spans its card').toBeLessThanOrEqual(1);
      expect(Math.abs(geo.gauge!.fill - geo.gauge!.frac * geo.gauge!.svg)).toBeLessThanOrEqual(1.5);
    }
    await shot(page, info, `inspector-${sample}`);
  });
}

for (const sample of SAMPLE_GRAPHS) {
  test(`Canvas 2 edge labels never cover a group header — ${sample}`, async ({ page }, info) => {
    await openStudio(page);
    await loadGraphSample(page, sample);
    await openTab(page, /Canvas 2/);
    const check = async (what: string) => {
      await waitForGraph(page);
      const g = await labelGeometry(page);
      expect(g.labels.length, `${what}: edge labels`).toBeGreaterThan(0);
      expect(g.heads.length, `${what}: group headers`).toBeGreaterThan(0);
      const hits = g.labels.flatMap((l) => g.heads.filter((h) => intersects(l.box, h.box)).map((h) => `${l.text} (${l.edge}) over ${h.group}`));
      expect(hits, `${what}: edge label / group header intersections`).toEqual([]);
    };
    await check('source view');
    await shot(page, info, `labels-${sample}`);
    // Collapsed cards carry their title too.
    const [first] = await expandedGroupTitles(page);
    await setGroupCollapsed(page, first!, true);
    await expect(page.getByRole('button', { name: /^Expand / })).toHaveCount(1);
    await check('first group collapsed');
  });

  test(`Canvas 2 is readable at first paint — ${sample}`, async ({ page }, info) => {
    await openStudio(page);
    await loadGraphSample(page, sample);
    await openTab(page, /Canvas 2/);
    await waitForGraph(page);
    const f = await minRenderedFontPx(page, 'graph-canvas', '[data-testid=graph-node], [data-testid=graph-node] *, [data-testid=layer-group] *');
    expect(f.count).toBeGreaterThan(3);
    expect(f.min, `smallest node text at zoom ${f.zoom.toFixed(2)}`).toBeGreaterThanOrEqual(10);
    // Anchored at the top: the first rows of the graph are on screen.
    const canvas = (await page.getByTestId('graph-canvas').locator('.react-flow').boundingBox())!;
    const geo = await graphGeometry(page);
    const top = Math.min(...geo.groups.map((g) => g.box.y), ...geo.ops.map((o) => o.box.y));
    expect(top).toBeGreaterThanOrEqual(canvas.y);
    expect(top).toBeLessThan(canvas.y + canvas.height / 2);
    await shot(page, info, `first-paint-${sample}`);
  });
}

test('Canvas 1 is readable at first paint; self-links render as a labelled, selectable loop', async ({ page }, info) => {
  await openStudio(page);
  await openTab(page, /Canvas 1/);
  const canvas = page.getByTestId('cluster-canvas');
  await waitForFlow(page, 'cluster-canvas');
  const f = await minRenderedFontPx(page, 'cluster-canvas', '[data-testid=cluster-node], [data-testid=cluster-node] *');
  expect(f.min, `smallest node text at zoom ${f.zoom.toFixed(2)}`).toBeGreaterThanOrEqual(10);

  // cluster_b300_single_node has link-node0-roce-fabric: node-0 -> node-0.
  const loop = canvas.locator('.react-flow__edge[data-id="link-node0-roce-fabric"]');
  const label = loop.locator('.react-flow__edge-textwrapper');
  await expect(label).toBeVisible();
  await expect(label).toContainText('roce');
  const flowBox = (await canvas.locator('.react-flow').boundingBox())!;
  const lb = (await label.boundingBox())!;
  expect(lb.x).toBeGreaterThanOrEqual(flowBox.x);
  expect(lb.y).toBeGreaterThanOrEqual(flowBox.y);
  expect(lb.x + lb.width).toBeLessThanOrEqual(flowBox.x + flowBox.width);
  expect(lb.y + lb.height).toBeLessThanOrEqual(flowBox.y + flowBox.height);
  // A real loop, not a stub: the path reaches out beside the node and the label sits outside it.
  const node = (await canvas.getByLabel('compute node-0').boundingBox())!;
  const path = (await loop.locator('path.react-flow__edge-path').boundingBox())!;
  expect(path.x + path.width).toBeGreaterThan(node.x + node.width + 10);
  expect(path.height).toBeGreaterThan(node.height);
  expect(intersects(lb, node)).toBe(false);
  await shot(page, info, 'cluster-self-loop');

  // Still selectable / editable: clicking the loop opens the link editor.
  await loop.locator('path.react-flow__edge-interaction').click({ position: { x: path.width - 2, y: path.height / 2 } });
  await expect(page.getByTestId('link-editor')).toBeVisible();
  await expect(page.getByTestId('link-editor')).toContainText('roce');
});

test('light and dark theme on every tab', async ({ page }, info) => {
  await openStudio(page);
  await run(page);
  const bg = () => page.evaluate(() => getComputedStyle(document.body).backgroundColor);
  const light = await bg();
  await page.getByRole('button', { name: 'Switch to dark theme' }).click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  const dark = await bg();
  expect(dark).not.toBe(light);
  for (const tab of TABS) {
    await openTab(page, tab.name);
    if (tab.panel === 'tabpanel-graph') await waitForGraph(page);
    // Panels / React Flow pick up the dark palette (no hard-coded light surface).
    const surfaces = await page.evaluate((id) => {
      const p = document.getElementById(id)!;
      return [...p.querySelectorAll('.panel, .react-flow__node .gnode, .react-flow__node .cnode, .react-flow')]
        .map((e) => getComputedStyle(e).backgroundColor)
        .filter((c) => c === 'rgb(255, 255, 255)');
    }, tab.panel);
    expect(surfaces, `white surfaces on ${tab.panel} in dark theme`).toEqual([]);
    const g = await panelGeometry(page);
    expect(g.main.scrollHeight).toBe(g.main.clientHeight);
    await shot(page, info, `dark-${tab.panel}`);
  }
  await page.getByRole('button', { name: 'Switch to light theme' }).click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
  expect(await bg()).toBe(light);
});

test('export buttons use an inline SVG icon (no font glyph)', async ({ page }) => {
  await openStudio(page);
  await run(page);
  await openTab(page, /Inspector/);
  const buttons = page.getByTestId('exports').getByRole('button');
  expect(await buttons.count()).toBeGreaterThan(0);
  for (const b of await buttons.all()) {
    await expect(b.locator('svg.btn-icon')).toHaveCount(1);
    expect(await b.textContent()).not.toMatch(/[⤓�]/);
  }
});

// Issue #53, item 4: user-level collapse / expand behaviour. A real double click on a group's
// button is two toggles (collapse, then expand again, because the card that replaces the box
// carries the Expand button at the same spot), and each toggle is applied exactly once — no
// lost or duplicated edit. A group whose header starts below the visible canvas is reached by
// panning, as a user would, and then toggles normally.
test('Canvas 2 group toggles are applied exactly once per click, including off-screen groups', async ({ page }) => {
  await openStudio(page);
  await loadGraphSample(page, 'mini_mla_sparse');
  await openTab(page, /Canvas 2/);
  await waitForGraph(page);
  const titles = await expandedGroupTitles(page);
  expect(titles.length).toBeGreaterThanOrEqual(3);
  const canvas = page.getByTestId('graph-canvas');
  const flow = (await canvas.locator('.react-flow').boundingBox())!;
  const last = titles[titles.length - 1]!;
  const lastBtn = canvas.getByRole('button', { name: `Collapse ${last}`, exact: true });
  // Precondition of the off-screen case: the last group header is outside the visible canvas.
  expect((await lastBtn.boundingBox())!.y).toBeGreaterThan(flow.y + flow.height);
  await setGroupCollapsed(page, last, true);
  await setGroupCollapsed(page, last, false);

  // Two quick clicks on the same spot: collapse, then expand — the document ends where it began
  // and Undo steps back through both edits one at a time.
  const first = titles[0]!;
  const btn = canvas.getByRole('button', { name: `Collapse ${first}`, exact: true });
  await revealInCanvas(page, 'graph-canvas', btn);
  const b = (await btn.boundingBox())!;
  await page.mouse.click(b.x + b.width / 2, b.y + b.height / 2);
  await expect(canvas.getByRole('button', { name: `Expand ${first}`, exact: true })).toHaveCount(1);
  await page.mouse.click(b.x + b.width / 2, b.y + b.height / 2);
  await expect(canvas.getByRole('button', { name: `Collapse ${first}`, exact: true })).toHaveCount(1);
  expect(await expandedGroupTitles(page)).toEqual(titles);
  await page.getByRole('button', { name: 'Undo', exact: true }).click();
  await expect(canvas.getByRole('button', { name: `Expand ${first}`, exact: true })).toHaveCount(1);
  await page.getByRole('button', { name: 'Undo', exact: true }).click();
  await expect(canvas.getByRole('button', { name: `Collapse ${first}`, exact: true })).toHaveCount(1);
  expect(await expandedGroupTitles(page)).toEqual(titles);
});
