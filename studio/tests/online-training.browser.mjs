// Explicit opt-in: native training, checkpoint resume, release execution and playback.
import assert from "node:assert/strict";
import { mkdir, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { chromium } from "playwright";
const base = process.env.ROBOGOGOGO_GUI_BASE_URL;
assert(base, "Set ROBOGOGOGO_GUI_BASE_URL to a disposable workbench");
const output =
  process.env.ROBOGOGOGO_TEST_OUTPUT ??
  "../runs/online-rl-qualification/browser.json";
await mkdir(dirname(output), { recursive: true });
const browser = await chromium.launch({
  headless: true,
  ...(process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE
    ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE }
    : {}),
  args: ["--no-sandbox", "--disable-dev-shm-usage"],
});
const page = await browser.newPage({ viewport: { width: 1500, height: 1100 } });
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
const api = async (path) => {
  const r = await page.request.get(base + "/api/workbench" + path);
  assert.equal(r.status(), 200, await r.text());
  return r.json();
};
const card = (id) =>
  page.locator(`[data-testid="online-training-run"][data-run-id="${id}"]`);
const wait = async (id, predicate) => {
  const end = Date.now() + 600000;
  while (Date.now() < end) {
    const r = await api(`/online-training/${id}`);
    assert(
      !["failed", "interrupted"].includes(r.status),
      r.error ?? JSON.stringify(r),
    );
    if (predicate(r)) return r;
    await page.waitForTimeout(500);
  }
  throw Error("Native learning timed out; inspect retained run log");
};
const resume = async (run) => {
  await page.goto(base + "/models/");
  const pending = page.waitForResponse(
    (r) =>
      r.url().endsWith(`/online-training/${run.id}/resume`) &&
      r.request().method() === "POST",
  );
  await card(run.id)
    .getByRole("button", { name: "Resume with twice the budget", exact: true })
    .click();
  const r = await pending;
  assert.equal(r.status(), 202, await r.text());
  return r.json();
};
const evidence = { schema: "robogogogo-online-browser-v1", status: "failed" };
try {
  let first;
  if (process.env.ROBOGOGOGO_TEST_ONLINE_RUN_ID)
    first = await api(
      `/online-training/${process.env.ROBOGOGOGO_TEST_ONLINE_RUN_ID}`,
    );
  else {
    await page.goto(base + "/models/?train=kinova-groceries#online-training");
    await page
      .getByLabel("Online training task", { exact: true })
      .selectOption("kinova-groceries");
    assert.equal(
      new URL(page.url()).searchParams.get("train"),
      "kinova-groceries",
    );
    await page.getByLabel("Simulation workers", { exact: true }).fill("1");
    await page.getByLabel("Interaction budget", { exact: true }).fill("1008");
    await page.getByLabel("Evaluation episodes", { exact: true }).fill("1");
    const pending = page.waitForResponse(
      (r) =>
        r.url().endsWith("/online-training") && r.request().method() === "POST",
    );
    await page
      .getByRole("button", { name: "Start online training", exact: true })
      .click();
    const r = await pending;
    assert.equal(r.status(), 202, await r.text());
    first = await r.json();
  }
  first = await wait(first.id, (r) => r.status === "completed");
  evidence.initial = {
    id: first.id,
    steps: first.progress.steps,
    evaluation: first.progress.evaluation,
  };
  let second = await resume(first);
  assert.equal(second.request.steps, first.request.steps * 2);
  await wait(
    second.id,
    (r) => r.status === "running" && r.progress?.steps > first.progress.steps,
  );
  await card(second.id)
    .getByRole("button", { name: "Stop and checkpoint", exact: true })
    .click();
  second = await wait(second.id, (r) => r.status === "cancelled");
  assert(second.can_resume);
  evidence.cancelled = { id: second.id, steps: second.progress.steps };
  let third = await resume(second);
  third = await wait(third.id, (r) => r.status === "completed");
  assert.equal(third.progress.resumed_steps, second.progress.steps);
  assert.equal(third.progress.steps, third.request.steps);
  evidence.resumed = {
    id: third.id,
    steps: third.progress.steps,
    evaluation: third.progress.evaluation,
  };
  await card(third.id)
    .getByRole("button", { name: "Open learned policy", exact: true })
    .click();
  await page.waitForURL(/\/workbench\/\?policy=/, { timeout: 90000 });
  const imported = await api(
    `/policies/${new URL(page.url()).searchParams.get("policy")}`,
  );
  assert.deepEqual(
    imported.graph.nodes.find((n) => n.type === "task").parameters.config
      .robots,
    ["Kinova3"],
  );
  await page.goto(base + "/models/");
  await card(third.id)
    .getByRole("button", { name: "Run learned policy", exact: true })
    .click();
  await page.waitForURL(/\/(?:workbench|simulate)\/\?job=/, { timeout: 90000 });
  const id = new URL(page.url()).searchParams.get("job");
  let job;
  for (let i = 0; i < 300; i++) {
    job = await api(`/jobs/${id}`);
    if (!["queued", "running"].includes(job.status)) break;
    await page.waitForTimeout(2000);
  }
  assert.equal(job.status, "succeeded", job.error ?? JSON.stringify(job));
  const recordings = await api(`/jobs/${id}/recordings`);
  assert.equal(recordings.length, 1);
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
  evidence.job = id;
  evidence.recordings = recordings.map((r) => ({
    id: r.id,
    success: r.success,
    steps: r.steps,
  }));
  await page.screenshot({ path: output + ".png", fullPage: true });
  assert.deepEqual(errors, []);
  evidence.status = "passed";
} finally {
  evidence.page_errors = errors;
  await writeFile(output, JSON.stringify(evidence, null, 2) + "\n");
  await browser.close();
}
console.log(
  "Native online training, stop/resume, release, simulation and playback passed",
);
