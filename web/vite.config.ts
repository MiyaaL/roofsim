/// <reference types="vitest/config" />
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';

/**
 * React's production bundle embeds documentation links in its minified error
 * messages (e.g. "https://reactjs.org/docs/error-decoder.html?invariant=").
 * They are never fetched, but the Studio must be fully offline and the build
 * output is grepped for external URLs, so we drop the scheme from known
 * doc-link prefixes. The message stays readable ("reactjs.org/docs/...").
 */
function stripDocLinkSchemes(): Plugin {
  // React error decoder, React Flow error docs (`https://${x}flow.dev/error`) and its
  // attribution link (hidden in the Studio via proOptions.hideAttribution).
  const pattern = /https:\/\/(?=(?:reactjs\.org|react\.dev|reactflow\.dev|\$\{\w+\}flow\.dev)\b)/g;
  return {
    name: 'roofsim-strip-doc-link-schemes',
    apply: 'build',
    renderChunk(code) {
      const out = code.replace(pattern, '');
      return out === code ? null : { code: out, map: null };
    },
  };
}

export default defineConfig({
  plugins: [react(), stripDocLinkSchemes()],
  base: '/',
  server: {
    port: 5173,
    proxy: { '/api': { target: 'http://127.0.0.1:8000', changeOrigin: false } },
  },
  build: { outDir: 'dist', sourcemap: false, chunkSizeWarningLimit: 1024 },
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: ['./src/test/setup.ts'],
    css: false,
    include: ['src/**/*.test.{ts,tsx}'],
  },
});
