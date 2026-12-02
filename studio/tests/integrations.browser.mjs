import assert from "node:assert/strict";
import { chromium } from "playwright";
import { readFile } from "node:fs/promises";

const base = process.env.ROBOGOGOGO_GUI_BASE_URL;
assert(
  base,
  "Set a disposable workbench URL with the example adapter installed",
);
const browser = await chromium.launch({
  headless: true,
  ...(process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE
    ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE }
    : {}),
  args: ["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 1100 } });
const errors = [];
const catalog = await fetch(base + "/api/workbench/integrations").then((r) =>
  r.json(),
);
page.on("pageerror", (error) => errors.push(error.message));
try {
  await page.route("**/api/workbench/system-check", (route) =>
    route.fulfill({
      json: {
        application_version: "0.20.0",
        python_version: "3.12",
        platform: "browser-test-fixture",
        architecture: "fixture",
        ready: true,
        core_ready: true,
        checks: [],
        runtimes: [],
        gpu: { available: false, devices: [] },
        scope:
          "Installation panel fixture; integration discovery uses the real API.",
      },
    }),
  );
  let unavailable = true;
  await page.route("**/api/workbench/integrations", (route) => {
    if (unavailable)
      return route.fulfill({
        status: 503,
        json: { detail: "Integration fixture unavailable" },
      });
    return route.continue();
  });
  await page.goto(base + "/settings/#integrations");
  const panel = page.getByRole("region", { name: "Integrations", exact: true });
  await panel
    .getByRole("alert")
    .getByText("Integration fixture unavailable")
    .waitFor();
  assert.equal(
    await panel.getByText("No integrations match your search.").count(),
    0,
  );
  unavailable = false;
  await panel
    .getByRole("button", { name: "Refresh integrations", exact: true })
    .click();
  await panel
    .getByLabel("Search integrations", { exact: true })
    .fill("example-pendulum");
  await panel
    .getByText(`1 of ${catalog.integrations.length} integrations`, {
      exact: true,
    })
    .waitFor();
  await panel.getByRole("cell", { name: "Inspectable", exact: true }).waitFor();
  await panel.getByText("Inspect example-pendulum", { exact: true }).click();
  await panel
    .getByText("Package: robogogogo-example-pendulum-adapter 0.1.0", {
      exact: true,
    })
    .waitFor();
  await panel.getByText(/This adapter runs in a child process/).waitFor();
  await panel
    .getByLabel("Search integrations", { exact: true })
    .fill("OpenVLA");
  await panel.getByRole("cell", { name: "Validated", exact: true }).waitFor();
  await panel
    .getByText("Inspect OpenVLA 7B · LIBERO Spatial", { exact: true })
    .click();
  await panel
    .getByText(/Checkpoint: openvla\/openvla-7b-finetuned-libero-spatial/)
    .waitFor();
  await panel
    .getByText(/Small software validation, not a benchmark ranking/)
    .waitFor();
  await panel
    .getByLabel("Search integrations", { exact: true })
    .fill("no-matching-integration");
  await panel
    .getByText("No integrations match your search.", { exact: true })
    .waitFor();
  await panel
    .getByLabel("Search integrations", { exact: true })
    .fill("example-pendulum");
  if (process.env.ROBOGOGOGO_GUI_SCREENSHOT)
    await panel.screenshot({ path: process.env.ROBOGOGOGO_GUI_SCREENSHOT });
  const graph = await readFile(
    new URL(
      "../../examples/integrations/pendulum-plugin/workflow.json",
      import.meta.url,
    ),
  );
  await page.goto(base + "/workbench/?template=policy");
  await page.getByTitle("Import workflow JSON", { exact: true }).waitFor();
  const fileChoice = page.waitForEvent("filechooser");
  await page.getByTitle("Import workflow JSON", { exact: true }).click();
  await (
    await fileChoice
  ).setFiles({
    name: "plugin-workflow.json",
    mimeType: "application/json",
    buffer: graph,
  });
  await page
    .getByText("Workflow imported. Review its settings before running.", {
      exact: true,
    })
    .waitFor();
  await page.getByRole("button", { name: "Validate", exact: true }).click();
  await page
    .getByText("Connections and settings are valid. Ready to run.", {
      exact: true,
    })
    .waitFor();
  const submitted = page.waitForResponse(
    (r) =>
      r.url().endsWith("/api/workbench/jobs") &&
      r.request().method() === "POST",
  );
  await page
    .getByRole("button", { name: "Run baseline check", exact: true })
    .click();
  const response = await submitted;
  assert.equal(response.status(), 202);
  const job = await response.json();
  const deadline = Date.now() + 30000;
  let completed;
  while (Date.now() < deadline) {
    const result = await page.request.get(
      `${base}/api/workbench/jobs/${job.id}`,
      {
        headers: { "Cache-Control": "no-cache" },
      },
    );
    assert.equal(result.status(), 200);
    completed = await result.json();
    if (["succeeded", "failed", "cancelled"].includes(completed.status)) break;
    await page.waitForTimeout(100);
  }
  assert.equal(completed?.status, "succeeded");
  const recording = await page.request.get(
    `${base}/api/workbench/jobs/${job.id}/recordings`,
  );
  const episodes = await recording.json();
  assert.equal(episodes.length, 1);
  assert.equal(episodes[0].steps, 4);
  assert.equal(episodes[0].success, null);
  assert.equal(episodes[0].instruction, "Balance the pendulum upright.");
  assert.deepEqual(errors, []);
  console.log(
    JSON.stringify(
      {
        checks: [
          "integration_api_error_recovery",
          "installed_plugin_distribution",
          "support_scope_and_checkpoint_identity",
          "search_and_empty_state",
          "native_plugin_workflow_import_validation_and_execution",
        ],
        browser_errors: errors,
      },
      null,
      2,
    ),
  );
} finally {
  await browser.close();
}
