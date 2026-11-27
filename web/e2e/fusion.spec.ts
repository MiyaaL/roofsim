/**
 * Real-stack fuse / unfuse flows on Canvas 2 (issue #28). The Source view must
 * show the graph_patch applied through `POST /api/v1/graph/patch/apply`, including
 * an unfuse-only patch, and the layout invariants of #29 / #31 must hold with a
 * supernode present. Runs once per viewport project (see playwright.config.ts).
 */
import { expect, test, type Page } from '@playwright/test';
import { graphGeometry, graphViolations, intersects, labelGeometry, loadGraphSample, openStudio, openTab, revealInCanvas, trackErrors, waitForGraph } from './studio';

const APPLY = '/api/v1/graph/patch/apply';
const PRESET_GROUP = 'dec_grouped_experts__megamoe';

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

/**
 * Click a Canvas 2 node (optionally with Shift) and wait until the selection took effect.
 * The node is panned into view first: a click on a node outside the visible canvas is
 * swallowed by the React Flow pane (issue #53).
 */
async function clickNode(page: Page, id: string, selected: string[], modifiers: ('Shift')[] = []): Promise<void> {
  await revealInCanvas(page, 'graph-canvas', node(page, id));
  await node(page, id).click({ modifiers });
  await expect(canvas(page).getByRole('button', { name: /^Fuse/ })).toHaveText(`Fuse (${selected.length})`);
  for (const s of selected) await expect(canvas(page).locator(`.react-flow__node[data-id="${s}"]`)).toHaveClass(/\bselected\b/);
}

/** Layout invariants (#29 / #31) of the currently displayed Canvas 2 view. */
async function expectCleanLayout(page: Page, what: string): Promise<void> {
  await waitForGraph(page);
  expect(graphViolations(await graphGeometry(page)), `${what}: overlaps`).toEqual([]);
  const g = await labelGeometry(page);
  const hits = g.labels.flatMap((l) => g.heads.filter((h) => intersects(l.box, h.box)).map((h) => `${l.text} (${l.edge}) over ${h.group}`));
  expect(hits, `${what}: edge label / group header intersections`).toEqual([]);
}

/** Wait until the Source view shows the API-applied patch (no pending preview). */
async function expectPreviewSettled(page: Page): Promise<void> {
  await expect(page.getByText('Applying graph_patch…')).toHaveCount(0);
  await expect(canvas(page).getByText(/see the Lowered view/)).toHaveCount(0);
}

test('fuse two adjacent ops on Canvas 2, then unfuse them (Source view)', async ({ page }) => {
  await openStudio(page);
  await openTab(page, /Canvas 2/);
  await waitForGraph(page);
  const members = ['dec_qkv_proj', 'dec_gqa_attn'];

  // Select two adjacent ops with the mouse (click, Shift+click) and fuse them.
  await clickNode(page, members[0]!, [members[0]!]);
  await clickNode(page, members[1]!, members, ['Shift']);
  const fuseBtn = canvas(page).getByRole('button', { name: /^Fuse/ });
  await expect(fuseBtn).toBeEnabled();
  await fuseBtn.click();
  const dialog = page.getByTestId('fuse-dialog');
  await dialog.getByLabel('group_id').fill('qkv_attn');
  await dialog.getByRole('button', { name: 'Fuse' }).click();
  await expect(dialog).toHaveCount(0);

  // The supernode replaces its members in the Source view.
  await expect(node(page, 'qkv_attn')).toContainText('fused_supernode');
  for (const m of members) await expect(node(page, m)).toHaveCount(0);
  await expect(canvas(page).getByTestId('patch-summary')).toHaveText('graph_patch: 1 group(s)');
  await expectCleanLayout(page, 'source view with a patch supernode');

  // Reloading the graph keeps the patch: the Source view re-applies it with one /apply call.
  const applied = page.waitForResponse((r) => r.url().endsWith(APPLY) && r.request().method() === 'POST');
  await loadGraphSample(page, 'mini_sparse_moe');
  const res = await applied;
  expect(res.status()).toBe(200);
  expect(res.request().postDataJSON()).toMatchObject({ graph_patch: { fusion_groups: [{ group_id: 'qkv_attn', member_node_ids: members }] } });
  await expectPreviewSettled(page);
  await expect(node(page, 'qkv_attn')).toContainText('fused_supernode');
  for (const m of members) await expect(node(page, m)).toHaveCount(0);
  await expectCleanLayout(page, 'source view re-applied after reload');

  // Unfuse: select the supernode, original nodes are back.
  await waitForGraph(page);
  await clickNode(page, 'qkv_attn', ['qkv_attn']);
  await expect(canvas(page).getByRole('button', { name: 'Unfuse' })).toBeEnabled();
  await canvas(page).getByRole('button', { name: 'Unfuse' }).click();
  await expect(node(page, 'qkv_attn')).toHaveCount(0);
  for (const m of members) await expect(node(page, m)).toHaveCount(1);
  await expect(canvas(page).getByTestId('patch-summary')).toHaveText('graph_patch: 0 group(s)');
  await expectCleanLayout(page, 'source view after unfuse');
});

test('unfuse the sglang_megamoe preset group: the Source view shows the un-fused nodes', async ({ page }) => {
  await openStudio(page);
  // Default samples: mini_sparse_moe + pd_dep4_megamoe (fusions.preset = sglang_megamoe).
  const dep = await page.request.get('/api/v1/samples/deployments/pd_dep4_megamoe');
  expect(((await dep.json()) as { fusions: { preset: string } }).fusions.preset).toBe('sglang_megamoe');
  await openTab(page, /Canvas 2/);
  await waitForGraph(page);

  // The preset supernode lives in the Lowered view; unfuse it there.
  await page.getByRole('radio', { name: /Lowered/ }).click();
  await expect(page.getByText('Lowering graph…')).toHaveCount(0);
  await expect(node(page, PRESET_GROUP)).toContainText('fused_supernode');
  await waitForGraph(page);
  // At 1280x800 this supernode lies below the visible canvas: the unconditional click here
  // was lost to the pane and `Unfuse` stayed disabled until the test timed out (1c619b3).
  await clickNode(page, PRESET_GROUP, [PRESET_GROUP]);
  await expect(canvas(page).getByRole('button', { name: 'Unfuse' })).toBeEnabled();
  await canvas(page).getByRole('button', { name: 'Unfuse' }).click();
  await expect(canvas(page).getByTestId('patch-summary')).toHaveText('graph_patch: 0 group(s), 1 unfuse');

  // Source view: the unfuse-only patch is applied through /graph/patch/apply (with the preset).
  await page.getByRole('radio', { name: /Source/ }).click();
  const applied = page.waitForResponse((r) => r.url().endsWith(APPLY) && r.request().method() === 'POST');
  await loadGraphSample(page, 'mini_sparse_moe'); // drop cached previews: force a fresh apply
  const res = await applied;
  expect(res.status()).toBe(200);
  const body = res.request().postDataJSON() as { graph_patch: { unfuse: string[] }; deployment?: { fusions: { preset: string } } };
  expect(body.graph_patch.unfuse).toEqual([PRESET_GROUP]);
  expect(body.deployment?.fusions.preset).toBe('sglang_megamoe');
  const graph = ((await res.json()) as { graph: { nodes: { node_id: string; op_type: string }[] } }).graph;
  expect(graph.nodes.some((n) => n.op_type === 'fused_supernode')).toBe(false);

  await expectPreviewSettled(page);
  await expect(node(page, PRESET_GROUP)).toHaveCount(0);
  await expect(canvas(page).getByTestId('graph-node')).toHaveCount(graph.nodes.length);
  for (const n of graph.nodes) await expect(node(page, n.node_id)).toHaveCount(1);
  await expectCleanLayout(page, 'source view with an unfuse-only patch');

  // The Lowered view agrees: the preset group stays un-fused.
  await page.getByRole('radio', { name: /Lowered/ }).click();
  await expect(page.getByText('Lowering graph…')).toHaveCount(0);
  await waitForGraph(page);
  await expect(node(page, PRESET_GROUP)).toHaveCount(0);
});
