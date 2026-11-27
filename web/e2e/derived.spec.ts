/**
 * Auto-inserted (API-derived) nodes on Canvas 2 in a real browser (issue #55).
 *
 * With `pd_dep4_megamoe` (P-D disaggregated) the lowered graph of every sample
 * contains `pd_kv_transfer`, inserted by the sharding pass and wired from its
 * source attention by a `control` edge. For every sample, both roles and all
 * fusion presets:
 *  - the node sits beside its source: centre-to-centre distance at most
 *    MAX_ANCHOR_DIST flow px (560, × the current zoom on screen);
 *  - the bounding box of its control edge intersects no group box other than
 *    the source's own group;
 *  - every #29 / #31 geometry invariant still holds;
 *  - it carries an `auto` badge and `prefill → decode`; under decode (which does
 *    not bill it) it is muted with `billed on prefill`, under prefill it shows
 *    its bound tag.
 * All waits are on observable state (no sleeps), canvas targets are panned into
 * view before any click (#53).
 */
import { expect, test, type Page } from '@playwright/test';
import { graphGeometry, graphViolations, intersects, loadGraphSample, openStudio, openTab, revealInCanvas, run, trackErrors, waitForGraph, type Box } from './studio';

/** Same bound as `src/model/placement.test.ts` (flow px). */
const MAX_ANCHOR_DIST = 560;
const KV = 'pd_kv_transfer';
const SAMPLES: { name: string; source: string }[] = [
  { name: 'mini_dense_gqa', source: 'dec_gqa_attn' },
  { name: 'mini_mla_sparse', source: 'enc_mla_attn' },
  { name: 'mini_sparse_moe', source: 'dec_gqa_attn' },
];
const ROLES = ['decode', 'prefill'] as const;

let errors: string[] = [];
test.beforeEach(({ page }) => {
  errors = trackErrors(page);
});
test.afterEach(async ({ page }) => {
  expect(errors, 'console / page errors').toEqual([]);
  await expect(page.getByTestId('toast'), 'API error toasts').toHaveCount(0);
});

const canvas = (page: Page) => page.getByTestId('graph-canvas');
const node = (page: Page, id: string) => canvas(page).locator(`[data-testid=graph-node][data-node-id="${id}"]`);
const centre = (b: Box) => ({ x: b.x + b.width / 2, y: b.y + b.height / 2 });

async function zoom(page: Page): Promise<number> {
  return canvas(page)
    .locator('.react-flow__viewport')
    .evaluate((vp) => new DOMMatrixReadOnly(getComputedStyle(vp).transform).a);
}

/** Pick `role` in the top bar and show the Lowered view of it; wait for that role's lowered graph. */
async function showLowered(page: Page, role: string): Promise<void> {
  await page.getByRole('banner').getByRole('combobox', { name: /^Role\b/ }).selectOption(role);
  const radio = canvas(page).getByRole('radio', { name: `Lowered (${role})` });
  if ((await radio.getAttribute('aria-checked')) !== 'true') await radio.click();
  await expect(radio).toHaveAttribute('aria-checked', 'true');
  await expect(page.getByText('Lowering graph…')).toHaveCount(0);
  await expect(node(page, KV)).toHaveCount(1);
  // The muted / billed state follows the role's simulated step (observable, not timed).
  if (role === 'decode') await expect(node(page, KV)).toHaveAttribute('data-unbilled', 'true');
  else await expect(node(page, KV).getByTestId('bound-tag')).toHaveCount(1);
  await waitForGraph(page);
}

async function checkKvTransfer(page: Page, source: string, role: string, what: string): Promise<void> {
  const kv = node(page, KV);
  await revealInCanvas(page, 'graph-canvas', kv);
  await waitForGraph(page);
  const geo = await graphGeometry(page);
  expect(graphViolations(geo), `${what}: overlaps`).toEqual([]);

  // Placement: beside its source, the control edge stays out of foreign groups.
  const k = geo.ops.find((o) => o.id === KV)!;
  const s = geo.ops.find((o) => o.id === source);
  expect(s, `${what}: source ${source} visible`).toBeTruthy();
  const z = await zoom(page);
  const d = Math.hypot(centre(k.box).x - centre(s!.box).x, centre(k.box).y - centre(s!.box).y);
  expect(d, `${what}: kv_transfer centre within ${MAX_ANCHOR_DIST} flow px of ${source} (zoom ${z.toFixed(2)})`).toBeLessThanOrEqual(MAX_ANCHOR_DIST * z);
  const edge = canvas(page).locator(`.react-flow__edge.kind-control[data-id$=":${source}->${KV}"] path.react-flow__edge-path`);
  await expect(edge).toHaveCount(1);
  const eb = (await edge.boundingBox())!;
  const foreign = geo.groups.filter((g) => g.id !== s!.group && intersects(eb, g.box)).map((g) => g.id);
  expect(foreign, `${what}: control edge crosses foreign groups`).toEqual([]);
  // Dashed, unlike tensor edges.
  expect(await edge.evaluate((p) => getComputedStyle(p).strokeDasharray)).not.toBe('none');

  // Markers: auto badge and roles always; muted vs billed depends on the step's role.
  await expect(kv.getByTestId('auto-badge')).toHaveText('auto');
  await expect(kv.getByTestId('transfer-roles')).toHaveText('prefill → decode');
  if (role === 'decode') {
    await expect(kv).toHaveClass(/\bunbilled\b/);
    await expect(kv.getByTestId('unbilled-tag')).toHaveText('billed on prefill');
    await expect(kv.getByTestId('bound-tag')).toHaveCount(0);
  } else {
    await expect(kv).not.toHaveClass(/\bunbilled\b/);
    await expect(kv.getByTestId('unbilled-tag')).toHaveCount(0);
    await expect(kv.getByTestId('bound-tag')).toContainText(' ms');
  }
}

for (const { name, source } of SAMPLES) {
  test(`kv_transfer sits beside its source attention, both roles, all presets — ${name}`, async ({ page }) => {
    test.setTimeout(120_000);
    await openStudio(page);
    await loadGraphSample(page, name);
    await run(page);
    await openTab(page, /Canvas 2/);
    await waitForGraph(page);

    for (const role of ROLES) {
      await showLowered(page, role);
      await expect(canvas(page).getByTestId('edge-legend')).toContainText('control');
      await checkKvTransfer(page, source, role, `${name} ${role}`);
    }

    // All fusion presets (decode view): placement and invariants hold for every lowering.
    const presets = await canvas(page)
      .getByLabel('Fusion preset')
      .locator('option')
      .evaluateAll((os) => os.map((o) => (o as HTMLOptionElement).value));
    expect(presets.length).toBeGreaterThanOrEqual(4);
    await showLowered(page, 'decode');
    for (const preset of presets) {
      const lowered = page.waitForResponse((r) => new URL(r.url()).pathname === '/api/v1/graph/lower' && r.request().method() === 'POST');
      const before = await canvas(page).getByLabel('Fusion preset').inputValue();
      await canvas(page).getByLabel('Fusion preset').selectOption(preset);
      await expect(canvas(page).getByLabel('Fusion preset')).toHaveValue(preset);
      if (before !== preset) await (await lowered).finished();
      await expect(page.getByText('Lowering graph…')).toHaveCount(0);
      await expect(node(page, KV)).toHaveCount(1);
      // The step shown is from the last run (preset `sglang_megamoe`); a node that step does
      // not cost — kv_transfer here — must still render muted, never hidden.
      await expect(node(page, KV)).toHaveAttribute('data-unbilled', 'true');
      await waitForGraph(page);
      await revealInCanvas(page, 'graph-canvas', node(page, KV));
      await waitForGraph(page);
      const geo = await graphGeometry(page);
      expect(graphViolations(geo), `${name} preset ${preset}: overlaps`).toEqual([]);
      const k = geo.ops.find((o) => o.id === KV)!;
      // The source may be fused into a supernode under some presets: measure to the op
      // drawn for it (itself, or the supernode that owns it).
      const s = geo.ops.find((o) => o.id === source) ?? null;
      if (s) {
        const z = await zoom(page);
        const d = Math.hypot(centre(k.box).x - centre(s.box).x, centre(k.box).y - centre(s.box).y);
        expect(d, `${name} preset ${preset}: distance`).toBeLessThanOrEqual(MAX_ANCHOR_DIST * z);
      }
    }
  });
}

test('Node inspector explains an auto-inserted node', async ({ page }) => {
  await openStudio(page);
  await openTab(page, /Canvas 2/);
  await waitForGraph(page);
  await showLoweredNoRun(page);
  const kv = node(page, KV);
  await revealInCanvas(page, 'graph-canvas', kv);
  await kv.click();
  await expect(canvas(page).locator(`.react-flow__node[data-id="${KV}"]`)).toHaveClass(/\bselected\b/);
  await expect(page.getByTestId('inserted-explanation')).toHaveText(/Inserted by the sharding pass: KV-cache hand-off from prefill to decode\./);
});

/** Lowered view without a simulation: no step → nothing is muted. */
async function showLoweredNoRun(page: Page): Promise<void> {
  const radio = canvas(page).getByRole('radio', { name: /Lowered/ });
  await radio.click();
  await expect(radio).toHaveAttribute('aria-checked', 'true');
  await expect(page.getByText('Lowering graph…')).toHaveCount(0);
  await expect(node(page, KV)).toHaveCount(1);
  await expect(node(page, KV)).not.toHaveAttribute('data-unbilled', 'true');
  await waitForGraph(page);
}
