/**
 * Auto-inserted (API-derived) nodes on Canvas 2 in a real browser (issue #55).
 *
 * With `pd_dep4_megamoe` (P-D disaggregated) the lowered graph of every sample
 * contains `pd_kv_transfer`, inserted by the sharding pass and wired from its
 * source attention by a `control` edge. For every sample, both roles and all
 * fusion presets (Lowered view):
 *  - the node sits beside its source: centre-to-centre distance at most
 *    MAX_ANCHOR_DIST flow px (560, × the current zoom on screen); when the
 *    source attention is fused into a supernode the distance is measured to
 *    that supernode (issue #74);
 *  - the bounding box of its control edge intersects no group box other than
 *    the source's own group;
 *  - every #29 / #31 geometry invariant still holds;
 *  - it carries an `auto` badge and `prefill → decode`; under decode (which does
 *    not bill it) it is muted with `billed on prefill`, under prefill it shows
 *    its bound tag.
 * A custom fuse of the source attention is also checked in the Source view
 * (supernode placement, billed state, #29 / #31 / #51 invariants) and in both
 * Lowered views, where kv_transfer must sit beside the supernode (issue #74).
 * All waits are on observable state (no sleeps), canvas targets are panned into
 * view before any click (#53).
 */
import { expect, test, type Page } from '@playwright/test';
import { graphGeometry, graphViolations, intersects, labelGeometry, loadGraphSample, openStudio, openTab, revealInCanvas, run, trackErrors, waitForGraph, type Box } from './studio';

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

type LoweredGraph = { nodes: { node_id: string; attributes?: { members?: { node_id?: string }[] } }[] };

/**
 * Record the body of every `POST /graph/lower` response by `role|preset`. The response
 * event fires before the client reads the body, so once the canvas shows a lowering its
 * graph is in the map (no polling, no sleeps).
 */
function recordLowerings(page: Page): Map<string, Promise<LoweredGraph | null>> {
  const out = new Map<string, Promise<LoweredGraph | null>>();
  page.on('response', (r) => {
    if (new URL(r.url()).pathname !== '/api/v1/graph/lower' || r.request().method() !== 'POST' || !r.ok()) return;
    const body = r.request().postDataJSON() as { role?: string | null; deployment: { fusions?: { preset?: string } } };
    out.set(
      `${body.role ?? ''}|${body.deployment.fusions?.preset ?? ''}`,
      r.json().then((j: { graph: LoweredGraph }) => j.graph, () => null),
    );
  });
  return out;
}

/** The op drawn for `source` in `graph`: itself, or the fused supernode whose members include it. */
function drawnFor(graph: LoweredGraph, source: string): string | null {
  if (graph.nodes.some((n) => n.node_id === source)) return source;
  return graph.nodes.find((n) => (n.attributes?.members ?? []).some((m) => m.node_id === source))?.node_id ?? null;
}

for (const { name, source } of SAMPLES) {
  test(`kv_transfer sits beside its source attention, both roles × all presets — ${name}`, async ({ page }) => {
    test.setTimeout(240_000);
    const lowerings = recordLowerings(page);
    await openStudio(page);
    await loadGraphSample(page, name);
    await run(page);
    await openTab(page, /Canvas 2/);
    await waitForGraph(page);

    const presetSelect = canvas(page).getByLabel('Fusion preset');
    const presets = await presetSelect.locator('option').evaluateAll((os) => os.map((o) => (o as HTMLOptionElement).value));
    expect(presets.length).toBeGreaterThanOrEqual(4);

    for (const role of ROLES) {
      await showLowered(page, role);
      await expect(canvas(page).getByTestId('edge-legend')).toContainText('control');
      for (const preset of presets) {
        const what = `${name} ${role} preset ${preset}`;
        if ((await presetSelect.inputValue()) !== preset) {
          const lowered = page.waitForResponse((r) => new URL(r.url()).pathname === '/api/v1/graph/lower' && r.request().method() === 'POST');
          await presetSelect.selectOption(preset);
          await (await lowered).finished();
        }
        await expect(presetSelect).toHaveValue(preset);
        await expect(page.getByText('Lowering graph…')).toHaveCount(0);
        await expect(node(page, KV)).toHaveCount(1);
        // The step shown is from the last run (preset `sglang_megamoe`); a node that step does
        // not cost — kv_transfer under decode — must still render muted, never hidden.
        if (role === 'decode') await expect(node(page, KV)).toHaveAttribute('data-unbilled', 'true');
        else await expect(node(page, KV).getByTestId('bound-tag')).toHaveCount(1);
        await waitForGraph(page);

        // The source attention may be fused into a supernode by a preset: measure to the op
        // drawn for it (itself, or the supernode that owns it) — never skip the check.
        const graph = await lowerings.get(`${role}|${preset}`);
        expect(graph, `${what}: lowered graph recorded`).toBeTruthy();
        const drawn = drawnFor(graph!, source);
        expect(drawn, `${what}: ${source} (or its supernode) in the lowered graph`).toBeTruthy();
        await checkKvTransfer(page, drawn!, role, what);
      }
    }
  });
}

test('custom fuse of the source attention: Source view supernode, kv_transfer beside the supernode', async ({ page }) => {
  test.setTimeout(120_000);
  const members = ['dec_qkv_proj', 'dec_gqa_attn'];
  const SUPER = 'qkv_attn';
  await openStudio(page); // default samples: mini_sparse_moe + pd_dep4_megamoe
  await openTab(page, /Canvas 2/);
  await waitForGraph(page);
  const sourceRadio = canvas(page).getByRole('radio', { name: /Source/ });
  await expect(sourceRadio).toHaveAttribute('aria-checked', 'true');

  // Flow-space position (independent of pan / zoom) and group of the top member before fusing.
  const flowPos = (id: string) =>
    canvas(page)
      .locator(`.react-flow__node[data-id="${id}"]`)
      .evaluate((el) => {
        const m = new DOMMatrixReadOnly(getComputedStyle(el).transform);
        return { x: Math.round(m.e), y: Math.round(m.f) };
      });
  const before = await Promise.all(members.map(flowPos));
  const top = before.reduce((a, b) => (b.y < a.y || (b.y === a.y && b.x < a.x) ? b : a));
  const groups = await Promise.all(members.map((m) => node(page, m).getAttribute('data-group-id')));
  expect(new Set(groups).size, 'members share one layer group').toBe(1);

  // Select both members with the mouse and fuse them in the Source view.
  for (const [i, m] of members.entries()) {
    await revealInCanvas(page, 'graph-canvas', node(page, m));
    await node(page, m).click({ modifiers: i ? ['Shift'] : [] });
    await expect(canvas(page).getByRole('button', { name: /^Fuse/ })).toHaveText(`Fuse (${i + 1})`);
  }
  await canvas(page).getByRole('button', { name: /^Fuse/ }).click();
  const dialog = page.getByTestId('fuse-dialog');
  await dialog.getByLabel('group_id').fill(SUPER);
  await dialog.getByRole('button', { name: 'Fuse' }).click();
  await expect(dialog).toHaveCount(0);
  await expect(canvas(page).getByTestId('patch-summary')).toHaveText('graph_patch: 1 group(s)');

  // Simulate with the patch: the step now bills the supernode.
  await run(page);
  await openTab(page, /Canvas 2/);
  await expect(sourceRadio).toHaveAttribute('aria-checked', 'true');
  await expect(page.getByText('Applying graph_patch…')).toHaveCount(0);
  const sn = node(page, SUPER);
  await expect(sn).toContainText('fused_supernode');
  for (const m of members) await expect(node(page, m)).toHaveCount(0);
  await waitForGraph(page);

  // Placement: at its top-most member's position, inside the members' group.
  expect(await flowPos(SUPER), 'supernode at its top member position').toEqual(top);
  await expect(sn).toHaveAttribute('data-group-id', groups[0]!);
  // Billed (the simulated step costs it), never muted; not an auto-inserted node.
  await expect(sn).not.toHaveClass(/\bunbilled\b/);
  await expect(sn).not.toHaveAttribute('data-unbilled', 'true');
  await expect(sn.getByTestId('unbilled-tag')).toHaveCount(0);
  await expect(sn.getByTestId('bound-tag')).toContainText(' ms');
  await expect(sn.getByTestId('auto-badge')).toHaveCount(0);
  // The Source view (patch applied, no lowering) has no kv_transfer.
  await expect(node(page, KV)).toHaveCount(0);

  // #29 / #31 / #51 invariants with the supernode present.
  await revealInCanvas(page, 'graph-canvas', sn);
  await waitForGraph(page);
  expect(graphViolations(await graphGeometry(page)), 'source view with a custom fuse: overlaps').toEqual([]);
  const labels = await labelGeometry(page);
  const hits = labels.labels.flatMap((l) => labels.heads.filter((h) => intersects(l.box, h.box)).map((h) => `${l.text} (${l.edge}) over ${h.group}`));
  expect(hits, 'source view with a custom fuse: edge label / group header intersections').toEqual([]);

  // Lowered views: kv_transfer hangs off the supernode, measured to the supernode.
  for (const role of ROLES) {
    await showLowered(page, role);
    await expect(node(page, SUPER)).toHaveCount(1);
    for (const m of members) await expect(node(page, m)).toHaveCount(0);
    await checkKvTransfer(page, SUPER, role, `custom fuse ${role}`);
  }
});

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
