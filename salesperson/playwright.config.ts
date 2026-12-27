import { defineConfig, devices } from '@playwright/test'

// The storefront is served by falkor-chat's FastAPI process at /shop, so
// Playwright is pointed at a *running* server rather than starting one: see
// "Running the demo" in ./README.md.
// Override the target with SALESPERSON_E2E_BASE_URL.
const baseURL =
  process.env.SALESPERSON_E2E_BASE_URL ?? 'http://127.0.0.1:8000/shop/'

export default defineConfig({
  testDir: './tests/e2e',
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 2 : 0,
  reporter: process.env.CI ? 'line' : 'list',
  use: {
    baseURL,
    trace: 'on-first-retry',
  },
  projects: [
    // The storefront is designed for a PC and stays usable on a phone
    // (docs/requirements/cyber-storefront.md, FR-12): the main size first,
    // then a small and a mid-size phone.
    {
      name: 'desktop-1440x900',
      use: { ...devices['Desktop Chrome'], viewport: { width: 1440, height: 900 } },
    },
    {
      name: 'mobile-360x740',
      use: { ...devices['Pixel 7'], viewport: { width: 360, height: 740 } },
    },
    {
      name: 'mobile-390x844',
      use: { ...devices['Pixel 7'], viewport: { width: 390, height: 844 } },
    },
  ],
})
