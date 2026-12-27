/// <reference types="vitest/config" />
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The bundle is served by falkor-chat's FastAPI process, mounted at /shop.
// `base` must match that mount point or every hashed asset URL 404s.
// See salesperson/README.md and docs/plans/salesperson-ui.md §4.2.
export default defineConfig({
  base: '/shop/',
  plugins: [react(), tailwindcss()],
  build: {
    outDir: 'dist',
    emptyOutDir: true,
  },
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: ['./vitest.setup.ts'],
    // Room for a busy machine: more than the 10 s a test may wait for one thing
    // (`asyncUtilTimeout` in `src/testing/shop.tsx`), or that wait never gets to report.
    testTimeout: 30_000,
    // Unit/component tests live beside the code they cover.
    // tests/e2e/** is Playwright's; Vitest must not try to run it.
    include: ['src/**/*.{test,spec}.{ts,tsx}'],
    exclude: ['node_modules/**', 'dist/**', 'tests/e2e/**'],
  },
})
