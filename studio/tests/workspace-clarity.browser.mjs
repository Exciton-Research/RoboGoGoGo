// Read-only real history plus explicit API fixtures for mixed sources and status transitions.
import assert from "node:assert/strict";
import { readFile, writeFile } from "node:fs/promises";
import { chromium } from "playwright";
const metadata = JSON.parse(
  await readFile(process.env.ROBOGOGOGO_TEST_SERVER_FILE, "utf8"),
);
const base = `http://127.0.0.1:${metadata.port}`,
  output = process.env.ROBOGOGOGO_TEST_OUTPUT;
const browser = await chromium.launch({
  headless: true,
  executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE,
  args: ["--no-sandbox", "--disable-dev-shm-usage"],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 1050 } }),
  errors = [];
page.on("pageerror", (e) => errors.push(e.message));
async function api(path) {
  const r = await page.request.get(base + "/api/workbench" + path);
  assert(r.ok(), path);
  return r.json();
}
const before = {
  jobs: (await api("/jobs")).map((j) => j.id).sort(),
  learning: (await api("/online-training")).map((r) => r.id).sort(),
};
const evidence = { status: "failed", checks: [] };
const counts = {
  workflows: {
    total: 122,
    statuses: { succeeded: 120, running: 1, queued: 1 },
    active: [
      { id: "live-sim", status: "running" },
      { id: "old-queued", status: "queued" },
    ],
  },
  training: {
    total: 3,
    statuses: { setting_up: 1, exporting: 1, cancelling: 1 },
    active: [
      { id: "learn-setup", status: "setting_up" },
      { id: "learn-export", status: "exporting" },
      { id: "learn-stop", status: "cancelling" },
    ],
  },
};
let offline = false;
try {
  await page.goto(base + "/runs/");
  await page.getByRole("region", { name: "Live workspace status" }).waitFor();
  const actual = await api("/activity");
  assert.equal(actual.workflows.total >= before.jobs.length, true);
  await page.getByLabel("Filter runs").waitFor();
  if (before.jobs.length) {
    await page.getByLabel("Find a run").fill(before.jobs[0].slice(0, 8));
    await page
      .locator(`a[href="/simulate/?job=${before.jobs[0]}"]`)
      .last()
      .waitFor();
    assert.equal(
      await page
        .locator(
          'section[aria-label="Simulation and training history"] a[data-status]',
        )
        .count(),
      1,
    );
    await page.getByLabel("Find a run").fill("");
  }
  await page.screenshot({ path: output + ".real-runs.png", fullPage: true });
  evidence.checks.push(
    "Real saved workflow and training history remains reachable and searchable",
  );
  if (before.jobs.length) {
    await page.goto(base + "/simulate/?job=" + before.jobs[0]);
    await page
      .getByRole("region", { name: "Simulation progress" })
      .locator("[data-origin]")
      .first()
      .waitFor();
    await page
      .getByRole("link", { name: "Use recorded data", exact: true })
      .waitFor();
    assert(
      (
        await page
          .getByRole("link", { name: "Use recorded data", exact: true })
          .getAttribute("href")
      ).includes(before.jobs[0]),
    );
  }
  await page.route("**/api/workbench/activity", (route) =>
    offline
      ? route.fulfill({ status: 503, json: { detail: "Offline test" } })
      : route.fulfill({ json: counts }),
  );
  const now = Date.now() / 1000;
  const job = (id, type) => ({
    id,
    name:
      type === "sample" ? "Supplied Panda recording" : "My Panda experiment",
    status: "succeeded",
    error: null,
    created_at: now,
    graph: {
      schema: "robogogogo-workflow-v1",
      name: "test",
      nodes: [{ id: "source", type, parameters: {}, position: { x: 0, y: 0 } }],
      edges: [],
    },
    nodes: {
      source: { status: "succeeded", message: "Finished", artifacts: [] },
    },
  });
  await page.route("**/api/workbench/jobs", (route) =>
    route.fulfill({
      json: [job("own-run", "rollout"), job("sample-run", "sample")],
    }),
  );
  await page.route("**/api/workbench/online-training", (route) =>
    route.fulfill({ json: [] }),
  );
  await page.goto(base + "/runs/");
  await page
    .getByRole("heading", { name: "5 active runs", exact: true })
    .waitFor();
  await page
    .getByRole("link", { name: /5 active runs: 2 workflows, 3 training/ })
    .waitFor();
  await page.getByText("Setting up · learn-se", { exact: false }).waitFor();
  assert.equal(
    await page
      .locator('a[data-status="succeeded"] [data-state="finished"]')
      .first()
      .innerText(),
    "Finished",
  );
  await page.getByLabel("Filter runs").selectOption("workspace");
  assert.equal(await page.locator("a[data-status]").count(), 1);
  assert.equal(
    await page.locator("a[data-status]").getAttribute("data-origin"),
    "workspace",
  );
  await page.getByLabel("Filter runs").selectOption("example");
  assert.equal(
    await page.locator("a[data-status]").getAttribute("data-origin"),
    "example",
  );
  await page.getByText("Supplied recording; no new robot evaluation").waitFor();
  await page.getByLabel("Filter runs").selectOption("all");
  const colors = await page
    .locator("a[data-status]")
    .evaluateAll((rows) =>
      rows.map((r) => getComputedStyle(r).borderLeftColor),
    );
  assert.notEqual(colors[0], colors[1]);
  await page.screenshot({ path: output + ".sources.png", fullPage: true });
  evidence.checks.push(
    "Examples and fresh results have text labels, different colors, filters, and distinct execution semantics",
  );
  counts.training.active = [];
  counts.training.statuses = { completed: 3 };
  await page
    .getByRole("heading", { name: "2 active runs", exact: true })
    .waitFor({ timeout: 12000 });
  offline = true;
  await page
    .getByRole("link", {
      name: "Run status unavailable; open Runs",
      exact: true,
    })
    .waitFor({ timeout: 12000 });
  await page
    .getByRole("heading", { name: "Live status unavailable", exact: true })
    .waitFor();
  offline = false;
  await page
    .getByRole("heading", { name: "2 active runs", exact: true })
    .waitFor({ timeout: 12000 });
  evidence.checks.push(
    "Live counts include queued, setup, export and stopping; polling detects changes and reports unavailable rather than false zero",
  );
  const episode = (job) => ({
    job,
    path: "source/episode.zip",
    note: "Original source retained",
    seed: 0,
    steps: 10,
    success: false,
    instruction: "Push",
  });
  await page.route("**/api/workbench/selections", (route) =>
    route.fulfill({
      json: [
        {
          id: "mixed-data",
          name: "Mixed training data",
          created_at: now,
          contract: {},
          episodes: [episode("own-run"), episode("sample-run")],
        },
        {
          id: "missing-data",
          name: "Unverified old data",
          created_at: now,
          contract: {},
          episodes: [episode("missing-source")],
        },
      ],
    }),
  );
  await page.route("**/api/workbench/jobs/*/recordings", (route) =>
    route.fulfill({
      json: [
        {
          path: "source/episode.zip",
          label: "Panda",
          steps: 10,
          hz: 10,
          seed: 0,
          task: "Push",
          success: false,
        },
      ],
    }),
  );
  await page.goto(base + "/datasets/?run=sample-run");
  await page.getByLabel("Source run", { exact: true }).waitFor();
  assert.equal(
    await page.getByLabel("Source run", { exact: true }).inputValue(),
    "sample-run",
  );
  await page
    .getByRole("heading", { name: "Mixed training data", exact: true })
    .locator("..")
    .locator('[data-origin="mixed"]')
    .waitFor();
  await page
    .getByRole("heading", { name: "Unverified old data", exact: true })
    .locator("..")
    .locator('[data-origin="unknown"]')
    .first()
    .waitFor();
  await page.getByLabel("Source run", { exact: true }).selectOption("own-run");
  assert.equal(new URL(page.url()).searchParams.get("run"), "own-run");
  await page.screenshot({ path: output + ".datasets.png", fullPage: true });
  evidence.checks.push(
    "Dataset copied links, source run labels, mixed selections and unavailable provenance remain explicit",
  );
  await page.goto(base + "/models/");
  await page
    .getByRole("heading", { name: "Saved trained policies", exact: true })
    .waitFor();
  await page.locator('[data-origin="published"]').first().waitFor();
  const library = await api("/trained-policies");
  if (library.models.some((model) => model.origin === "RoboPolicy")) {
    await page
      .locator('[data-testid="trained-policy-card"] [data-origin="imported"]')
      .first()
      .waitFor();
    await page
      .getByText("A prepared release may have been trained elsewhere.", {
        exact: false,
      })
      .waitFor();
  }
  evidence.checks.push(
    "Published recipes and prepared releases do not claim to be the user's own training",
  );
  for (const width of [390, 320]) {
    await page.setViewportSize({ width, height: 844 });
    for (const path of [
      "/",
      "/runs/",
      "/datasets/?run=sample-run",
      "/models/",
    ]) {
      await page.goto(base + path);
      await page
        .getByRole("link", { name: /2 active runs: 2 workflows/ })
        .waitFor();
      assert(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
        `${width} ${path} overflow`,
      );
      assert(
        await page
          .getByRole("link", { name: /2 active runs: 2 workflows/ })
          .isVisible(),
      );
    }
    await page
      .getByRole("button", { name: "Open navigation", exact: true })
      .click();
    await page
      .getByRole("navigation", { name: "Application" })
      .getByRole("link", { name: "Settings", exact: true })
      .waitFor();
  }
  await page.screenshot({ path: output + ".mobile.png", fullPage: true });
  evidence.checks.push(
    "Active status stays visible at 390px and 320px with all navigation accessible and no overflow",
  );
  assert.deepEqual(
    {
      jobs: (await api("/jobs")).map((j) => j.id).sort(),
      learning: (await api("/online-training")).map((r) => r.id).sort(),
    },
    before,
  );
  assert.deepEqual(errors, []);
  evidence.status = "passed";
} finally {
  evidence.page_errors = errors;
  await writeFile(output, JSON.stringify(evidence, null, 2) + "\n");
  await browser.close();
}
console.log(
  "Workspace provenance, live status, datasets, filters, mobile and preserved history passed",
);
