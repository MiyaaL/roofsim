/**
 * Real-browser layout tests for RoofSim Studio (issue #29).
 *
 * Starts the real stack — `roofsim serve` on a free loopback port serving the
 * built bundle in `web/dist` — and drives it with headless Chromium.
 *
 * Environment:
 *  - ROOFSIM_PYTHON   Python interpreter with roofsim's server extras (default: `python3`).
 *  - ROOFSIM_E2E_PORT Port for the server (default: a free port picked at startup).
 *  - ROOFSIM_E2E_SHOTS Directory for opt-in full-page screenshots (see e2e/layout.spec.ts).
 * Run `npm run build` first (CI does); the server refuses to start without `dist/`.
 */
import { execFileSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, devices } from '@playwright/test';

const webDir = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(webDir, '..');

// The config is evaluated by the runner and again by every worker: pick the port once
// and hand it to the workers through the environment.
if (!process.env.ROOFSIM_E2E_PORT) {
  process.env.ROOFSIM_E2E_PORT = execFileSync(
    process.execPath,
    ['-e', "const s=require('net').createServer();s.listen(0,'127.0.0.1',()=>{process.stdout.write(String(s.address().port));s.close();})"],
    { encoding: 'utf8' },
  ).trim();
}
const port = Number(process.env.ROOFSIM_E2E_PORT);
const python = process.env.ROOFSIM_PYTHON || 'python3';
const baseURL = `http://127.0.0.1:${port}`;

const VIEWPORTS = [
  { name: '1280x800', viewport: { width: 1280, height: 800 } },
  { name: '1555x977', viewport: { width: 1555, height: 977 } },
  { name: '2560x1272', viewport: { width: 2560, height: 1272 } },
];

export default defineConfig({
  testDir: './e2e',
  outputDir: './test-results',
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  // Deliberately 0 locally and in CI: a flaky test is a bug to fix, never to retry away (#53).
  retries: 0,
  workers: process.env.CI ? 2 : 4,
  timeout: 60_000,
  expect: { timeout: 15_000 },
  reporter: process.env.CI ? [['list'], ['html', { open: 'never', outputFolder: 'playwright-report' }]] : 'list',
  use: {
    baseURL,
    screenshot: 'only-on-failure',
    trace: 'retain-on-failure',
  },
  projects: VIEWPORTS.map((v) => ({
    name: v.name,
    use: { ...devices['Desktop Chrome'], viewport: v.viewport, deviceScaleFactor: 1 },
  })),
  webServer: {
    command: `"${python}" -m roofsim.cli serve --host 127.0.0.1 --port ${port} --static "${path.join(webDir, 'dist')}"`,
    cwd: repoRoot,
    env: { ...process.env, PYTHONPATH: [path.join(repoRoot, 'src'), process.env.PYTHONPATH].filter(Boolean).join(path.delimiter) } as Record<string, string>,
    url: `${baseURL}/api/v1/health`,
    reuseExistingServer: false,
    timeout: 60_000,
    stdout: 'pipe',
    stderr: 'pipe',
  },
});
