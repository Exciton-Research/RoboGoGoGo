// Real saved metrics + downloaded artifacts; edge cases use API fixtures, never training.
import assert from "node:assert/strict";
import { readFile, writeFile, mkdir } from "node:fs/promises";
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
const page = await browser.newPage({
    viewport: { width: 1440, height: 1050 },
    acceptDownloads: true,
  }),
  errors = [];
page.on("pageerror", (e) => errors.push(e.message));
async function api(path) {
  const r = await page.request.get(base + "/api/workbench" + path);
  assert(r.ok(), path);
  return r.json();
}
async function download(action, name) {
  const event = page.waitForEvent("download");
  await action();
  const file = await event;
  await file.saveAs(output + "." + name);
  return readFile(output + "." + name);
}
const before = {
  jobs: (await api("/jobs")).map((j) => j.id).sort(),
  learning: (await api("/online-training")).map((r) => r.id).sort(),
};
const evidence = { status: "failed", checks: [] };
try {
  let chosen;
  for (const run of await api("/online-training")) {
    if (
      !["completed", "cancelled", "interrupted", "failed"].includes(run.status)
    )
      continue;
    const metrics = await api(`/online-training/${run.id}/metrics`);
    if (
      metrics.records.filter((r) => Number.isFinite(r["train/critic_loss"]))
        .length >= 2
    ) {
      chosen = { run, metrics };
      break;
    }
  }
  assert(chosen, "Need a saved terminal SAC experiment with measured loss");
  const id = chosen.run.id;
  await page.goto(base + `/train/?run=${id}`);
  await page.getByLabel("Chart measurement", { exact: true }).waitFor();
  await page
    .getByLabel("Chart measurement", { exact: true })
    .selectOption("train/critic_loss");
  const canvas = page.getByRole("img", {
    name: "Critic loss by Environment interactions",
    exact: true,
  });
  await canvas.waitFor();
  assert.equal(
    Number(await canvas.getAttribute("data-points")),
    chosen.metrics.records.filter((r) =>
      Number.isFinite(r["train/critic_loss"]),
    ).length,
  );
  const png = await download(
    () =>
      page
        .getByRole("button", { name: "Download Critic loss PNG", exact: true })
        .click(),
    "loss.png",
  );
  assert.equal(png.subarray(1, 4).toString(), "PNG");
  assert(png.length > 4000);
  const csv = (
    await download(
      () =>
        page
          .getByRole("button", { name: "Download plotted CSV", exact: true })
          .click(),
      "loss.csv",
    )
  ).toString();
  assert(csv.includes('"environment_interactions"'));
  assert(csv.includes('"train/critic_loss"'));
  assert(csv.includes(String(chosen.metrics.records[0].steps)));
  const raw = (
    await download(
      () =>
        page
          .getByRole("link", {
            name: "Download raw metrics JSONL",
            exact: true,
          })
          .click(),
      "raw.jsonl",
    )
  ).toString();
  assert(raw.trim().split("\n").length >= chosen.metrics.records.length);
  assert(
    raw
      .trim()
      .split("\n")
      .every((line) => Number.isFinite(JSON.parse(line).steps)),
  );
  const json = JSON.parse(
    (
      await download(
        () =>
          page
            .getByRole("button", {
              name: "Download experiment JSON",
              exact: true,
            })
            .click(),
        "experiment.json",
      )
    ).toString(),
  );
  assert.equal(json.id, id);
  assert.deepEqual(json.request, chosen.run.request);
  await page
    .getByRole("button", { name: "Run checkpoint in simulation", exact: true })
    .waitFor();
  await page
    .getByLabel("Chart horizontal axis", { exact: true })
    .selectOption("updates");
  await page.reload();
  await page
    .getByRole("img", { name: "Critic loss by Optimizer updates", exact: true })
    .waitFor();
  assert.equal(
    new URL(page.url()).searchParams.get("metric"),
    "train/critic_loss",
  );
  assert.equal(new URL(page.url()).searchParams.get("x"), "updates");
  await page.screenshot({ path: output + ".real.png", fullPage: true });
  evidence.real_run = id;
  evidence.real_metric_records = chosen.metrics.records.length;
  evidence.checks.push(
    "Real SAC history uses measured interactions/updates, restores chart URLs, exports PNG/CSV/raw JSONL and exact experiment settings",
  );
  const fixture = {
    records: [
      {
        steps: 100,
        updates: 0,
        elapsed_seconds: 1,
        "train/critic_loss": 1,
        "train/actor_loss": -1,
      },
      { steps: 750, updates: 3, elapsed_seconds: 4, "train/critic_loss": 0.4 },
      {
        steps: 1200,
        updates: 7,
        elapsed_seconds: 10,
        "train/critic_loss": 0.1,
        "train/actor_loss": 0,
      },
      {
        steps: 10000,
        updates: 100,
        elapsed_seconds: 30,
        "train/critic_loss": 0.01,
        "train/actor_loss": -2,
      },
    ],
    available_records: 4000,
    returned_records: 4,
    sampled: true,
    truncated: true,
    skipped_records: 1,
    first_step: 100,
    last_step: 10000,
  };
  let mode = "data";
  await page.route(`**/api/workbench/online-training/${id}/metrics`, (route) =>
    mode === "error"
      ? route.fulfill({
          status: 503,
          json: { detail: "Metric history temporarily unavailable" },
        })
      : route.fulfill({
          json:
            mode === "empty"
              ? {
                  ...fixture,
                  records: [],
                  available_records: 0,
                  returned_records: 0,
                  sampled: false,
                  truncated: false,
                  skipped_records: 0,
                  first_step: null,
                  last_step: null,
                }
              : fixture,
        }),
  );
  await page.goto(base + `/train/?run=${id}&metric=train%2Fcritic_loss`);
  await page.getByLabel("Chart measurement", { exact: true }).waitFor();
  await page
    .getByLabel("Chart vertical scale", { exact: true })
    .selectOption("logarithmic");
  await page
    .getByLabel("Chart measurement", { exact: true })
    .selectOption("train/actor_loss");
  assert.equal(
    await page.getByLabel("Chart vertical scale", { exact: true }).inputValue(),
    "linear",
  );
  await page
    .getByText("Logarithmic view is unavailable for this measurement", {
      exact: false,
    })
    .waitFor();
  assert.equal(
    await page
      .getByRole("img", {
        name: "Actor loss by Environment interactions",
        exact: true,
      })
      .getAttribute("data-points"),
    "3",
  );
  await page
    .getByText("Recorded values · latest 100 displayed records", {
      exact: true,
    })
    .click();
  await page
    .getByRole("row")
    .filter({ has: page.getByRole("cell", { name: "750", exact: true }) })
    .getByRole("cell", { name: "Not reported", exact: true })
    .waitFor();
  await page
    .getByText("Short spikes may be omitted", { exact: false })
    .waitFor();
  await page
    .getByText("Earlier measurements remain in the raw download", {
      exact: false,
    })
    .waitFor();
  await page.screenshot({ path: output + ".negative.png", fullPage: true });
  mode = "empty";
  await page.reload();
  await page
    .getByText("No recorded measurements yet", { exact: false })
    .waitFor();
  assert.equal(
    await page.getByLabel("Chart measurement", { exact: true }).count(),
    0,
  );
  mode = "error";
  await page.reload();
  await page
    .getByRole("button", { name: "Retry loading curves", exact: true })
    .waitFor();
  evidence.checks.push(
    "Negative/zero loss stays linear, missing values remain gaps, limits/skipped records are disclosed and empty/offline states never invent data",
  );
  const jobs = ["one", "two", "mixed"].map((id, i) => ({
    id,
    name: `Test policy ${id}`,
    status: "succeeded",
    created_at: 1700000000 + i,
    graph: {
      nodes: [
        { type: "rollout", parameters: {} },
        ...(id === "mixed" ? [{ type: "sample", parameters: {} }] : []),
      ],
      edges: [],
    },
    nodes: {},
  }));
  await page.route("**/api/workbench/jobs", (route) =>
    route.fulfill({ json: jobs }),
  );
  await page.route("**/api/workbench/comparisons", (route) =>
    route.fulfill({
      json: {
        url: "/saved-report",
        result: {
          matched_conditions: false,
          notes: ["Different seed coverage"],
          runs: [
            {
              label: "Measured policy",
              trials: 4,
              errors: 0,
              native_success_rate: 0.5,
              mean_steps: 400,
              mean_inference_seconds: 0.003,
            },
            {
              label: "Unknown outcome",
              trials: 4,
              errors: 1,
              native_success_rate: null,
              mean_steps: 0,
              mean_inference_seconds: null,
            },
          ],
        },
      },
    }),
  );
  await page.goto(base + "/compare/");
  await page.getByText("Test policy one", { exact: true }).waitFor();
  assert.equal(
    await page.getByText("Test policy mixed", { exact: true }).count(),
    0,
  );
  await page.getByRole("checkbox").filter({ visible: true }).count();
  await page
    .locator("label")
    .filter({ has: page.getByText("Test policy one", { exact: true }) })
    .getByRole("checkbox")
    .check();
  await page
    .locator("label")
    .filter({ has: page.getByText("Test policy two", { exact: true }) })
    .getByRole("checkbox")
    .check();
  await page
    .getByRole("button", { name: "Compare 2 runs", exact: true })
    .click();
  await page
    .getByRole("heading", { name: "Conditions differ", exact: true })
    .waitFor();
  assert.equal(
    await page
      .getByRole("img", {
        name: "Native task success by run by Simulation run",
        exact: true,
      })
      .getAttribute("data-points"),
    "1",
  );
  await page
    .getByText("Unknown outcomes have no bar.", { exact: false })
    .waitFor();
  const comparison = JSON.parse(
    (
      await download(
        () =>
          page
            .getByRole("button", {
              name: "Download comparison JSON",
              exact: true,
            })
            .click(),
        "comparison.json",
      )
    ).toString(),
  );
  assert.equal(comparison.runs[1].native_success_rate, null);
  await page.screenshot({ path: output + ".comparison.png", fullPage: true });
  evidence.checks.push(
    "Comparison charts preserve unknown rates, errors and mismatched conditions, exclude mixed example workflows and export exact data",
  );
  mode = "data";
  for (const width of [390, 320]) {
    await page.setViewportSize({ width, height: 844 });
    await page.goto(base + `/train/?run=${id}&metric=train%2Factor_loss`);
    await page
      .getByRole("img", {
        name: "Actor loss by Environment interactions",
        exact: true,
      })
      .waitFor();
    assert(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
      `Training ${width} overflow`,
    );
  }
  await page.screenshot({ path: output + ".mobile.png", fullPage: true });
  evidence.checks.push(
    "Research charts, controls, exports and the top simulation shortcut fit 390px and 320px screens",
  );
  assert.deepEqual(
    {
      jobs: (await api("/jobs")).map((j) => j.id).sort(),
      learning: (await api("/online-training")).map((r) => r.id).sort(),
    },
    before,
  );
  assert.deepEqual(errors, []);
  evidence.page_errors = errors;
  evidence.status = "passed";
} finally {
  evidence.page_errors = errors;
  await writeFile(output, JSON.stringify(evidence, null, 2) + "\n");
  await browser.close();
}
console.log(
  "Research curves, charts, export data, edge cases, comparisons and mobile passed",
);
