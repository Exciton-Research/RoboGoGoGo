// Native experiment lifecycle through the guided UI; use a disposable workspace.
import assert from "node:assert/strict";
import { readFile, writeFile, mkdir } from "node:fs/promises";
import { dirname } from "node:path";
import { chromium } from "playwright";
const server = process.env.ROBOGOGOGO_TEST_SERVER_FILE
  ? JSON.parse(await readFile(process.env.ROBOGOGOGO_TEST_SERVER_FILE, "utf8"))
  : null;
const base =
  process.env.ROBOGOGOGO_GUI_BASE_URL ?? `http://127.0.0.1:${server.port}`;
const output =
  process.env.ROBOGOGOGO_TEST_OUTPUT ??
  "../runs/training-ux-qualification/browser.json";
await mkdir(dirname(output), { recursive: true });
const algorithm = process.env.ROBOGOGOGO_TEST_ALGORITHM ?? "sac";
const browser = await chromium.launch({
  headless: true,
  ...(process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE
    ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE }
    : {}),
  args: ["--no-sandbox", "--disable-dev-shm-usage"],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 1050 } });
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
const evidence = {
  schema: "robogogogo-training-experience-browser-v1",
  status: "failed",
  checks: [],
};
async function api(path) {
  const r = await page.request.get(base + "/api/workbench" + path);
  assert(r.ok(), await r.text());
  return r.json();
}
async function waitRun(id, predicate) {
  const end = Date.now() + 900000;
  while (Date.now() < end) {
    const r = await api("/online-training/" + id);
    assert(!["failed", "interrupted"].includes(r.status), JSON.stringify(r));
    if (predicate(r)) return r;
    await page.waitForTimeout(750);
  }
  throw Error("Training timed out " + id);
}
async function nextRun(button) {
  const old = new URL(page.url()).searchParams.get("run");
  const posted = page.waitForResponse(
    (r) =>
      r.url().includes("/api/workbench/online-training") &&
      r.request().method() === "POST" &&
      !r.url().endsWith("/cancel"),
  );
  await button.click();
  assert.equal((await posted).status(), 202);
  await page.waitForFunction(
    (old) =>
      location.pathname === "/train/" &&
      new URL(location.href).searchParams.has("run") &&
      new URL(location.href).searchParams.get("run") !== old,
    old,
  );
  return new URL(page.url()).searchParams.get("run");
}
try {
  await page.goto(base + "/train/");
  await page
    .getByRole("heading", {
      name: "What should your robot practise?",
      exact: true,
    })
    .waitFor();
  assert.equal(
    await page.getByLabel("Online training task", { exact: true }).inputValue(),
    "",
  );
  assert(
    await page
      .getByRole("button", { name: "Continue to training plan", exact: true })
      .isDisabled(),
  );
  assert.equal(
    await page.getByLabel("Learning algorithm", { exact: true }).count(),
    0,
  );
  await page.screenshot({ path: output + ".task.png", fullPage: true });
  await page
    .getByLabel("Online training task", { exact: true })
    .selectOption("kinova-groceries");
  await page
    .getByRole("button", { name: "Continue to training plan", exact: true })
    .click();
  assert(
    !(await page.getByLabel("Learning algorithm", { exact: true }).isVisible()),
  );
  await page.getByRole("radio", { name: /Choose my own budget/ }).check();
  await page.getByLabel("Interaction budget", { exact: true }).fill("1008");
  if (
    !(await page.getByLabel("Learning algorithm", { exact: true }).isVisible())
  )
    await page.getByText("Advanced settings", { exact: true }).click();
  await page
    .getByLabel("Learning algorithm", { exact: true })
    .selectOption(algorithm);
  if (process.env.ROBOGOGOGO_TEST_PHYSICAL_VARIATION)
    await page.getByLabel("Vary physical parameters", { exact: true }).check();
  assert.equal(
    await page.getByLabel("Simulation workers", { exact: true }).inputValue(),
    "1",
  );
  await page
    .getByRole("button", { name: "Review experiment", exact: true })
    .click();
  assert.equal((await api("/online-training")).length, 0);
  await page.getByText("Exact experiment settings", { exact: true }).click();
  const expected = JSON.parse(
    await page
      .locator('section[aria-label="Review training experiment"] pre')
      .textContent(),
  );
  assert.equal(expected.steps, 1008);
  assert.equal(expected.workers, 1);
  assert.equal(expected.algorithm, algorithm);
  assert.equal(expected.environment.robots[0], "Kinova3");
  const review = page.url();
  await page.reload();
  await page
    .getByRole("heading", { name: "3. Review your experiment", exact: true })
    .waitFor();
  assert.equal(page.url(), review);
  await page.screenshot({ path: output + ".review.png", fullPage: true });
  const firstId = await nextRun(
    page.getByRole("button", { name: "Start training", exact: true }),
  );
  evidence.first = firstId;
  const first = await waitRun(firstId, (r) => r.status === "completed");
  assert.equal(first.checkpoint_steps, 1008);
  assert(first.baseline_evaluation && first.final_evaluation);
  assert.equal(first.request.environment.kwargs.physics.observations, true);
  assert.equal(first.request.steps, expected.steps);
  await page
    .getByRole("heading", { name: "What did the policy achieve?", exact: true })
    .waitFor({ timeout: 30000 });
  assert.equal(
    await page.getByLabel("Interaction budget", { exact: true }).count(),
    0,
  );
  evidence.checks.push(
    "Task choice is explicit, expert settings are hidden and review survives reload without starting work",
  );
  evidence.checks.push(
    "Real native learning exports a policy and displays its saved baseline, final evaluation and checkpoint",
  );
  await page.screenshot({ path: output + ".result.png", fullPage: true });
  await page
    .getByLabel("Additional practice actions", { exact: true })
    .fill("8192");
  const secondId = await nextRun(
    page.getByRole("button", { name: "Continue from checkpoint", exact: true }),
  );
  await waitRun(
    secondId,
    (r) =>
      r.status === "running" &&
      (r.progress?.steps ?? 0) > first.checkpoint_steps + 100,
  );
  await page
    .getByRole("button", { name: "Stop and save progress", exact: true })
    .click();
  const stopped = await waitRun(secondId, (r) => r.status === "cancelled");
  assert(stopped.can_resume);
  assert(stopped.checkpoint_steps > first.checkpoint_steps);
  await page
    .getByLabel("Additional practice actions", { exact: true })
    .fill("16");
  const finalId = await nextRun(
    page.getByRole("button", { name: "Continue from checkpoint", exact: true }),
  );
  const final = await waitRun(finalId, (r) => r.status === "completed");
  assert.equal(final.request.steps, stopped.checkpoint_steps + 16);
  assert.equal(final.checkpoint_steps, final.request.steps);
  evidence.continuation = {
    stopped: stopped.checkpoint_steps,
    additional: 16,
    final: final.checkpoint_steps,
    parent: secondId,
    id: finalId,
  };
  evidence.checks.push(
    "Stopping retains a real checkpoint and continuation adds exactly the chosen amount of practice",
  );
  await page
    .getByRole("button", { name: "Run checkpoint in simulation", exact: true })
    .click();
  await page.waitForURL(/\/simulate\/\?job=/, { timeout: 90000 });
  const jobId = new URL(page.url()).searchParams.get("job");
  const deadline = Date.now() + 600000;
  let job;
  while (Date.now() < deadline) {
    job = await api("/jobs/" + jobId);
    if (!["queued", "running"].includes(job.status)) break;
    await page.waitForTimeout(1500);
  }
  assert.equal(job.status, "succeeded", JSON.stringify(job));
  const recordings = await api(`/jobs/${jobId}/recordings`);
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
  evidence.checks.push(
    "The exact exported policy runs in Simulate and its recording plays",
  );
  evidence.native_evaluation = {
    before: first.baseline_evaluation,
    after: first.final_evaluation,
  };
  evidence.recording = {
    job: jobId,
    success: recordings[0].success,
    steps: recordings[0].steps,
  };
  if (process.env.ROBOGOGOGO_TEST_PHYSICAL_VARIATION) {
    await page.goto(base + "/train/?run=" + finalId);
    await page
      .getByRole("button", { name: "Test physical changes", exact: true })
      .click();
    await page.waitForURL(/\/compare\/\?evaluation=/, { timeout: 90000 });
    const evaluationId = new URL(page.url()).searchParams.get("evaluation");
    const end = Date.now() + 1200000;
    let evaluation;
    while (Date.now() < end) {
      evaluation = await api("/evaluations/" + evaluationId);
      if (!["queued", "running"].includes(evaluation.status)) break;
      await page.waitForTimeout(1500);
    }
    assert.equal(evaluation.status, "completed");
    assert.equal(evaluation.cells.flatMap((c) => c.trials).length, 9);
    assert(evaluation.cells.every((c) => c.status === "succeeded"));
    evidence.physical_evaluation = evaluationId;
  }
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(base + "/train/");
  await page
    .getByRole("heading", {
      name: "What should your robot practise?",
      exact: true,
    })
    .waitFor();
  assert(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  await page.screenshot({ path: output + ".mobile.png", fullPage: true });
  assert.deepEqual(errors, []);
  evidence.status = "passed";
} finally {
  evidence.page_errors = errors;
  await writeFile(output, JSON.stringify(evidence, null, 2) + "\n");
  await browser.close();
}
console.log(
  "Guided native training, actual evaluations, stop/resume, policy playback and mobile passed",
);
