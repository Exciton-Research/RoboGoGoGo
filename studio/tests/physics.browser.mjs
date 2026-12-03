import assert from "node:assert/strict";
import { writeFile } from "node:fs/promises";
import { chromium } from "playwright";
const base = process.env.ROBOGOGOGO_GUI_BASE_URL;
const output = process.env.ROBOGOGOGO_TEST_OUTPUT;
const browser = await chromium.launch({
  headless: true,
  executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE,
  args: ["--no-sandbox", "--disable-dev-shm-usage"],
});
const page = await browser.newPage({ viewport: { width: 1500, height: 1100 } });
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
const evidence = { schema: "robogogogo-physics-browser-v1", status: "failed" };
async function api(path, body) {
  const r =
    body === undefined
      ? await page.request.get(base + "/api/workbench" + path)
      : await page.request.post(base + "/api/workbench" + path, { data: body });
  assert(r.ok(), await r.text());
  return r.json();
}
async function wait(path, predicate, limit = 900000) {
  const end = Date.now() + limit;
  while (Date.now() < end) {
    const r = await api(path);
    assert(!["failed", "interrupted"].includes(r.status), JSON.stringify(r));
    if (predicate(r)) return r;
    await page.waitForTimeout(1500);
  }
  throw Error("Timed out " + path);
}
const card = (id) =>
  page.locator(`[data-testid="online-training-run"][data-run-id="${id}"]`);
try {
  await page.goto(base + "/models/?train=kinova-groceries#online-training");
  await page
    .getByLabel("Learning algorithm", { exact: true })
    .selectOption("tdmpc2");
  assert.equal(
    await page.getByLabel("Simulation workers", { exact: true }).inputValue(),
    "1",
  );
  assert(
    await page
      .getByLabel("Use physical observations", { exact: true })
      .isChecked(),
  );
  await page.getByLabel("Vary physical parameters", { exact: true }).check();
  await page.getByLabel("Interaction budget", { exact: true }).fill("1008");
  await page.getByLabel("Evaluation episodes", { exact: true }).fill("1");
  const pending = process.env.ROBOGOGOGO_TEST_PHYSICS_RUN_ID
    ? null
    : page.waitForResponse(
        (r) =>
          r.url().endsWith("/online-training") &&
          r.request().method() === "POST",
      );
  let run;
  if (pending) {
    await page
      .getByRole("button", { name: "Start online training", exact: true })
      .click();
    const response = await pending;
    assert.equal(response.status(), 202, await response.text());
    run = await response.json();
  } else
    run = await api(
      "/online-training/" + process.env.ROBOGOGOGO_TEST_PHYSICS_RUN_ID,
    );
  evidence.id = run.id;
  assert.equal(run.request.algorithm, "tdmpc2");
  assert.equal(run.request.environment.kwargs.physics.observations, true);
  assert.deepEqual(run.request.environment.kwargs.physics.mass_scale, [0.5, 2]);
  run = await wait(
    "/online-training/" + run.id,
    (r) => r.status === "completed",
  );
  evidence.training = {
    steps: run.progress.steps,
    updates: run.progress.updates,
    evaluation: run.progress.evaluation,
  };
  assert.equal(run.progress.steps, 1008);
  await card(run.id)
    .getByRole("button", { name: "Open learned policy", exact: true })
    .click();
  await page.waitForURL(/\/workbench\/\?policy=/, { timeout: 120000 });
  const policy = await api(
    "/policies/" + new URL(page.url()).searchParams.get("policy"),
  );
  assert.equal(
    policy.graph.nodes.find((n) => n.type === "task").parameters.config.kwargs
      .physics.observations,
    true,
  );
  await page.goto(base + "/models/");
  if (process.env.ROBOGOGOGO_TEST_PHYSICS_JOB_ID)
    await page.goto(
      base + "/workbench/?job=" + process.env.ROBOGOGOGO_TEST_PHYSICS_JOB_ID,
    );
  else
    await card(run.id)
      .getByRole("button", { name: "Run learned policy", exact: true })
      .click();
  await page.waitForURL(/\/(?:workbench|simulate)\/\?job=/, {
    timeout: 120000,
  });
  const id = new URL(page.url()).searchParams.get("job");
  const job = await wait(
    "/jobs/" + id,
    (r) => !["queued", "running"].includes(r.status),
  );
  assert.equal(job.status, "succeeded", JSON.stringify(job));
  const recordings = await api("/jobs/" + id + "/recordings");
  assert.equal(recordings.length, 1);
  await page
    .getByText("Physical feedback", { exact: true })
    .waitFor({ timeout: 60000 });
  await page
    .getByRole("button", { name: "Play recording", exact: true })
    .click();
  await page.waitForFunction(
    () =>
      Number(
        document
          .querySelector('[data-testid="recording-frame-position"]')
          ?.textContent?.split("/")[0] ?? 0,
      ) > 0,
  );
  await page.getByText("Physical feedback", { exact: true }).waitFor();
  evidence.job = id;
  evidence.recordings = recordings;
  await page.screenshot({ path: output + ".png", fullPage: true });
  await page.goto(base + "/models/");
  if (process.env.ROBOGOGOGO_TEST_PHYSICS_EVALUATION_ID)
    await page.goto(
      base +
        "/compare/?evaluation=" +
        process.env.ROBOGOGOGO_TEST_PHYSICS_EVALUATION_ID,
    );
  else
    await card(run.id)
      .getByRole("button", { name: "Evaluate physical changes", exact: true })
      .click();
  await page.waitForURL(/\/compare\/\?evaluation=/, { timeout: 120000 });
  const evalId = new URL(page.url()).searchParams.get("evaluation");
  const evaluation = await wait(
    "/evaluations/" + evalId,
    (r) => !["queued", "running"].includes(r.status),
  );
  assert.equal(evaluation.status, "completed", JSON.stringify(evaluation));
  assert.equal(evaluation.completed_cases, 3);
  assert.equal(evaluation.cells.flatMap((c) => c.trials).length, 9);
  assert(evaluation.cells.every((c) => c.status === "succeeded"));
  evidence.evaluation = evaluation;
  assert.deepEqual(errors, []);
  evidence.status = "passed";
} finally {
  evidence.page_errors = errors;
  await writeFile(output, JSON.stringify(evidence, null, 2) + "\n");
  await browser.close();
}
