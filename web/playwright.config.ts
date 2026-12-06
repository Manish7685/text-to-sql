import { defineConfig } from '@playwright/test'

/**
 * Opt-in live test (P1-R57): the real UI against the real FastAPI server and a real GGUF model,
 * with no mocks. Run with T2S_E2E_LIVE=1 and T2S_ARTIFACT_ROOT set (see e2e/live.spec.ts).
 * Uses the installed Microsoft Edge, so no browser download is needed.
 */
const live = process.env.T2S_E2E_LIVE === '1'

export default defineConfig({
  testDir: 'e2e',
  timeout: 600_000,
  workers: 1,
  reporter: [['list']],
  use: {
    baseURL: 'http://localhost:5173',
    channel: 'msedge',
    viewport: { width: 1400, height: 1000 },
  },
  webServer: live
    ? [
        {
          // The API from the repository root; it loads a model only on the first generation.
          command: 'python -m uv run --no-sync python -m text2sql.api --port 8000',
          cwd: '..',
          url: 'http://127.0.0.1:8000/v1/health',
          reuseExistingServer: true,
          timeout: 120_000,
          stdout: 'pipe',
          stderr: 'pipe',
        },
        {
          command: 'npm run dev',
          url: 'http://localhost:5173',
          reuseExistingServer: true,
          timeout: 60_000,
        },
      ]
    : [],
})
