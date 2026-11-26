/** Shared helpers for the Studio real-browser layout tests. */
import { expect, type Page } from '@playwright/test';

export type Box = { x: number; y: number; width: number; height: number };

/** Tolerance (CSS px) for sub-pixel rounding of transformed React Flow nodes. */
export const EPS = 0.5;

export function intersects(a: Box, b: Box, eps = EPS): boolean {
  return a.x + eps < b.x + b.width && b.x + eps < a.x + a.width && a.y + eps < b.y + b.height && b.y + eps < a.y + a.height;
}

/** Collects console errors and uncaught page errors for the whole test. */
export function trackErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(`pageerror: ${e.message}`));
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(`console: ${m.text()}`);
  });
  return errors;
}

/** Open the Studio and wait until the default samples are loaded (Run enabled). */
export async function openStudio(page: Page): Promise<void> {
  await page.goto('/');
  await expect(page.getByRole('button', { name: 'Run', exact: true })).toBeEnabled();
}

export async function loadGraphSample(page: Page, name: string): Promise<void> {
  await page.getByRole('button', { name: /Samples/ }).click();
  await page.getByRole('menu', { name: 'Load sample' }).getByRole('menuitem', { name, exact: true }).first().click();
  await expect(page.getByRole('menu', { name: 'Load sample' })).toHaveCount(0);
}

/** Press Run and wait for the results (checked on the Inspector tab, which is then left open). */
export async function run(page: Page): Promise<void> {
  await page.getByRole('button', { name: 'Run', exact: true }).click();
  await openTab(page, /Inspector/);
  await expect(page.getByTestId('result-row').first()).toBeVisible({ timeout: 30_000 });
  await expect(page.getByRole('button', { name: 'Run', exact: true })).toBeEnabled();
}

export async function openTab(page: Page, name: RegExp): Promise<void> {
  await page.getByRole('tab', { name }).click();
  await expect(page.getByRole('tab', { name })).toHaveAttribute('aria-selected', 'true');
}

/** Wait until React Flow has measured and shown every node on Canvas 2. */
export async function waitForGraph(page: Page): Promise<void> {
  const canvas = page.getByTestId('graph-canvas');
  await expect(canvas.locator('.react-flow__node').first()).toBeVisible();
  await expect
    .poll(() => canvas.evaluate((el) => [...el.querySelectorAll<HTMLElement>('.react-flow__node')].every((n) => getComputedStyle(n).visibility !== 'hidden')))
    .toBe(true);
  // Let fitView / layout settle (positions stable across two animation frames).
  await expect
    .poll(async () => {
      const read = () => canvas.evaluate((el) => [...el.querySelectorAll('.react-flow__node')].map((n) => JSON.stringify(n.getBoundingClientRect())).join('|'));
      const a = await read();
      await page.waitForTimeout(100);
      return a === (await read());
    })
    .toBe(true);
}

export interface PanelGeometry {
  tabsBottom: number;
  main: { scrollHeight: number; clientHeight: number; top: number };
  panels: { id: string; hidden: boolean; width: number; height: number; top: number }[];
}

export function panelGeometry(page: Page): Promise<PanelGeometry> {
  return page.evaluate(() => {
    const main = document.querySelector<HTMLElement>('.main')!;
    const tabs = document.querySelector('[role=tablist]')!.getBoundingClientRect();
    return {
      tabsBottom: tabs.bottom,
      main: { scrollHeight: main.scrollHeight, clientHeight: main.clientHeight, top: main.getBoundingClientRect().top },
      panels: [...main.querySelectorAll<HTMLElement>(':scope > [role=tabpanel]')].map((p) => {
        const r = p.getBoundingClientRect();
        return { id: p.id, hidden: p.hidden, width: r.width, height: r.height, top: r.top };
      }),
    };
  });
}

export interface GraphGeometry {
  ops: { id: string; group: string; box: Box }[];
  groups: { id: string; collapsed: boolean; box: Box; head: Box }[];
}

export function graphGeometry(page: Page): Promise<GraphGeometry> {
  return page.getByTestId('graph-canvas').evaluate((root) => {
    const box = (el: Element) => {
      const r = el.getBoundingClientRect();
      return { x: r.x, y: r.y, width: r.width, height: r.height };
    };
    return {
      ops: [...root.querySelectorAll<HTMLElement>('[data-testid=graph-node]')].map((el) => ({
        id: el.dataset.nodeId!,
        group: el.dataset.groupId ?? '',
        box: box(el),
      })),
      groups: [...root.querySelectorAll<HTMLElement>('[data-testid=layer-group]')].map((el) => ({
        id: el.dataset.groupId!,
        collapsed: el.classList.contains('group-card'),
        box: box(el),
        head: box(el.querySelector('.group-head')!),
      })),
    };
  });
}

/** Every geometric invariant of Canvas 2; returns human-readable violations. */
export function graphViolations(g: GraphGeometry): string[] {
  const out: string[] = [];
  const { ops, groups } = g;
  for (let i = 0; i < ops.length; i++)
    for (let j = i + 1; j < ops.length; j++) if (intersects(ops[i]!.box, ops[j]!.box)) out.push(`op/op ${ops[i]!.id} ~ ${ops[j]!.id}`);
  for (let i = 0; i < groups.length; i++)
    for (let j = i + 1; j < groups.length; j++) if (intersects(groups[i]!.box, groups[j]!.box)) out.push(`group/group ${groups[i]!.id} ~ ${groups[j]!.id}`);
  for (const o of ops)
    for (const gr of groups) {
      if (o.group !== gr.id && intersects(o.box, gr.box)) out.push(`op ${o.id} inside foreign group ${gr.id}`);
      if (intersects(o.box, gr.head)) out.push(`group header ${gr.id} covered by ${o.id}`);
    }
  for (const gr of groups) {
    const inside = gr.head.x >= gr.box.x - EPS && gr.head.y >= gr.box.y - EPS && gr.head.x + gr.head.width <= gr.box.x + gr.box.width + EPS && gr.head.y + gr.head.height <= gr.box.y + gr.box.height + EPS;
    if (!inside) out.push(`group header ${gr.id} sticks out of its box`);
  }
  return out;
}

export interface InspectorGeometry {
  overflow: string[];
  bars: { cellLeft: number; cellRight: number; left: number; right: number }[];
  wrapped: string[];
  gauge: { svg: number; container: number; fill: number; frac: number } | null;
  bodies: { title: string; scrollWidth: number; clientWidth: number }[];
}

export function inspectorGeometry(page: Page): Promise<InspectorGeometry> {
  return page.getByTestId('inspector').evaluate((root) => {
    const overflow: string[] = [];
    const bodies: InspectorGeometry['bodies'] = [];
    for (const panel of root.querySelectorAll<HTMLElement>(':scope > .panel')) {
      const pr = panel.getBoundingClientRect();
      const title = panel.querySelector('h3')?.textContent ?? '?';
      const body = panel.querySelector<HTMLElement>('.panel-body')!;
      bodies.push({ title, scrollWidth: body.scrollWidth, clientWidth: body.clientWidth });
      for (const el of panel.querySelectorAll('*')) {
        const r = el.getBoundingClientRect();
        if (!r.width || !r.height) continue;
        if (r.right > pr.right + 0.5 || r.left < pr.left - 0.5) {
          overflow.push(`${title}: <${el.tagName.toLowerCase()} class="${el.getAttribute('class') ?? ''}"> [${Math.round(r.left)}, ${Math.round(r.right)}] outside panel [${Math.round(pr.left)}, ${Math.round(pr.right)}]`);
          if (overflow.length > 20) break;
        }
      }
    }
    const bars = [...root.querySelectorAll('[data-testid=bar-cell]')].map((td) => {
      const c = td.getBoundingClientRect();
      const s = td.querySelector('svg')!.getBoundingClientRect();
      return { cellLeft: c.left, cellRight: c.right, left: s.left, right: s.right };
    });
    // A cell's text wraps when its text nodes span more than one line box.
    const lines = (el: Element) => {
      const range = document.createRange();
      range.selectNodeContents(el);
      const tops = new Set([...range.getClientRects()].filter((r) => r.width > 0).map((r) => Math.round(r.top)));
      return tops.size;
    };
    const wrapped = [...root.querySelectorAll('td.num, td.nowrap, [data-testid=op-breakdown] td.bound-tag')]
      .filter((td) => lines(td) > 1)
      .map((td) => `${td.className}: ${td.textContent}`);
    const g = root.querySelector('[data-testid=hbm-gauge]');
    const svg = g?.querySelector('svg');
    const fill = g?.querySelector('[data-testid=hbm-gauge-fill]');
    const now = Number(svg?.getAttribute('aria-valuenow'));
    const max = Number(svg?.getAttribute('aria-valuemax'));
    return {
      overflow,
      bars,
      wrapped,
      bodies,
      gauge:
        g && svg && fill
          ? { svg: svg.getBoundingClientRect().width, container: g.getBoundingClientRect().width, fill: fill.getBoundingClientRect().width, frac: max ? Math.min(1, now / max) : 0 }
          : null,
    };
  });
}

export interface LabelGeometry {
  labels: { edge: string; text: string; box: Box }[];
  heads: { group: string; box: Box }[];
}

/** Rendered edge-label boxes and group-header boxes on Canvas 2 (issue #31). */
export function labelGeometry(page: Page): Promise<LabelGeometry> {
  return page.getByTestId('graph-canvas').evaluate((root) => {
    const box = (el: Element) => {
      const r = el.getBoundingClientRect();
      return { x: r.x, y: r.y, width: r.width, height: r.height };
    };
    return {
      labels: [...root.querySelectorAll('.react-flow__edge')]
        .map((e) => ({ e, t: e.querySelector('.react-flow__edge-textwrapper') }))
        .filter((x) => !!x.t)
        .map(({ e, t }) => ({ edge: e.getAttribute('data-id') ?? '', text: t!.textContent ?? '', box: box(t!) })),
      heads: [...root.querySelectorAll<HTMLElement>('[data-testid=layer-group]')].map((g) => ({
        group: g.dataset.groupId!,
        box: box(g.classList.contains('group-card') ? g : g.querySelector('.group-head')!),
      })),
    };
  });
}

/** Smallest rendered (on-screen, zoom-scaled) font size of any text inside `selector` under `testId`. */
export function minRenderedFontPx(page: Page, testId: string, selector: string): Promise<{ min: number; count: number; zoom: number }> {
  return page.getByTestId(testId).evaluate(
    (root, sel) => {
      const vp = root.querySelector<HTMLElement>('.react-flow__viewport')!;
      const zoom = new DOMMatrixReadOnly(getComputedStyle(vp).transform).a;
      let min = Infinity;
      let count = 0;
      for (const el of root.querySelectorAll<HTMLElement>(sel)) {
        const hasText = [...el.childNodes].some((n) => n.nodeType === Node.TEXT_NODE && n.textContent!.trim());
        if (!hasText) continue;
        count += 1;
        min = Math.min(min, parseFloat(getComputedStyle(el).fontSize) * zoom);
      }
      return { min, count, zoom };
    },
    selector,
  );
}
