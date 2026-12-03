// Real built UI + native pretrained policy; use a disposable workspace.
import assert from "node:assert/strict";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { chromium } from "playwright";
const metadata = process.env.ROBOGOGOGO_TEST_SERVER_FILE
  ? JSON.parse(await readFile(process.env.ROBOGOGOGO_TEST_SERVER_FILE, "utf8"))
  : null;
const base =
  process.env.ROBOGOGOGO_GUI_BASE_URL ??
  (metadata && `http://127.0.0.1:${metadata.port}`);
assert(base, "Set a disposable workbench URL");
const output =
  process.env.ROBOGOGOGO_TEST_OUTPUT ??
  "../runs/navigation-qualification/browser.json";
await mkdir(dirname(output), { recursive: true });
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
  schema: "robogogogo-onboarding-browser-v1",
  status: "failed",
  checks: [],
};
const api = async (path) => {
  const r = await page.request.get(base + "/api/workbench" + path);
  assert(r.ok(), await r.text());
  return r.json();
};
try {
  const response = await page.goto(base + "/");
  assert.equal(response.status(), 200);
  await page
    .getByRole("heading", {
      name: "Run a robot. See what happens.",
      exact: true,
    })
    .waitFor();
  assert.deepEqual(
    await page
      .getByRole("navigation", { name: "Application", exact: true })
      .getByRole("link")
      .allTextContents(),
    ["Start", "Simulate", "Train", "Runs", "Library"],
  );
  assert.equal(await page.locator(".react-flow").count(), 0);
  await page.screenshot({ path: output + ".start.png", fullPage: true });
  const initial = await api("/jobs");
  let id = process.env.ROBOGOGOGO_TEST_ONBOARDING_JOB;
  if (!id) {
    const submitted = page.waitForResponse(
      (r) =>
        r.url().endsWith("/api/workbench/jobs") &&
        r.request().method() === "POST",
    );
    await page
      .getByRole("button", { name: "Run Panda pushing", exact: true })
      .click();
    const result = await submitted;
    assert.equal(result.status(), 202);
    await page.waitForURL(/\/simulate\/\?job=/, { timeout: 90000 });
    id = new URL(page.url()).searchParams.get("job");
  } else await page.goto(base + "/simulate/?job=" + id);
  evidence.job = id;
  evidence.checks.push(
    "Start launches a paired pretrained policy with one click",
  );
  await page
    .getByRole("region", { name: "Simulation progress", exact: true })
    .waitFor();
  assert.equal(await page.locator(".react-flow").count(), 0);
  const deadline = Date.now() + 900000;
  let job;
  while (Date.now() < deadline) {
    job = await api("/jobs/" + id);
    assert(
      !["failed", "cancelled", "interrupted"].includes(job.status),
      JSON.stringify(job),
    );
    if (job.status === "succeeded") break;
    await page.waitForTimeout(1500);
  }
  assert.equal(job.status, "succeeded", JSON.stringify(job));
  const recordings = await api(`/jobs/${id}/recordings`);
  assert.equal(recordings.length, 1);
  assert.equal(typeof recordings[0].success, "boolean");
  const play = page.getByRole("button", {
    name: "Play recording",
    exact: true,
  });
  await play.waitFor({ timeout: 60000 });
  await play.click();
  await page.waitForFunction(
    () =>
      Number(
        document
          .querySelector('[data-testid="recording-frame-position"]')
          ?.textContent?.split("/")[0] ?? 0,
      ) > 0,
  );
  await page
    .getByTestId("robot-camera-frame")
    .evaluate((image) => image.decode());
  await page.getByText("Native task outcomes", { exact: true }).waitFor();
  evidence.recordings = recordings;
  evidence.checks.push(
    "Native camera, outcome and recording playback work without opening the graph",
  );
  await page.screenshot({ path: output + ".simulate.png", fullPage: true });
  await page.reload();
  await page.getByRole("button", { name: "Run again", exact: true }).waitFor();
  assert.equal(new URL(page.url()).searchParams.get("job"), id);
  assert.equal(
    (await api("/jobs")).length,
    initial.length + (process.env.ROBOGOGOGO_TEST_ONBOARDING_JOB ? 0 : 1),
  );
  await page
    .getByRole("navigation", { name: "Application", exact: true })
    .getByRole("link", { name: "Runs", exact: true })
    .click();
  await page
    .getByRole("heading", { name: "Pick up where you left off.", exact: true })
    .waitFor();
  await page.locator(`a[href="/simulate/?job=${id}"]`).first().click();
  await page.getByRole("button", { name: "Run again", exact: true }).waitFor();
  evidence.checks.push(
    "Runs and copied/reloaded links reopen the saved attempt without resubmitting it",
  );
  await page
    .getByRole("button", { name: "Advanced editor", exact: true })
    .click();
  await page.waitForURL(/\/workbench\/\?job=/);
  await page.locator(".react-flow__node").first().waitFor();
  evidence.checks.push(
    "The same saved graph remains available in the advanced editor",
  );
  await page.goto(base + "/train/?train=kinova-groceries&algorithm=tdmpc2");
  assert.equal(
    await page.getByLabel("Online training task", { exact: true }).inputValue(),
    "kinova-groceries",
  );
  await page
    .getByRole("button", { name: "Continue to training plan", exact: true })
    .click();
  await page.getByText("Advanced settings", { exact: true }).click();
  await page.waitForFunction(
    () =>
      document.querySelector('[aria-label="Learning algorithm"]')?.value ===
      "tdmpc2",
  );
  assert.equal(
    await page.getByLabel("Simulation workers", { exact: true }).inputValue(),
    "1",
  );
  await page.goto(base + "/models/?train=kinova-groceries#online-training");
  await page.getByLabel("Online training task", { exact: true }).waitFor();
  for (const path of [
    "/models/",
    "/datasets/",
    "/packages/",
    "/simulators/",
    "/examples/",
    "/help/",
    "/settings/",
  ]) {
    const r = await page.request.get(base + path);
    assert.equal(r.status(), 200, path);
  }
  await page.goto(base + "/library/");
  for (const name of [
    "Robots & assets",
    "Environments",
    "Models",
    "Datasets",
    "Packages",
  ])
    await page.getByRole("heading", { name, exact: true }).waitFor();
  evidence.checks.push(
    "Training selection, legacy deep links and all resource pages remain available",
  );
  await page.goto(base + "/simulate/?template=missing-starter");
  await page
    .getByRole("alert")
    .getByText("This simulation is unavailable. Choose another task below.", {
      exact: true,
    })
    .waitFor();
  assert(
    await page
      .getByRole("button", { name: "Run simulation", exact: true })
      .isDisabled(),
  );
  await page
    .getByLabel("Robot task and policy", { exact: true })
    .selectOption("template:sb3-panda-push");
  await page
    .getByRole("button", { name: "Run simulation", exact: true })
    .waitFor({ state: "visible" });
  await page.waitForFunction(
    () =>
      !Array.from(document.querySelectorAll("button")).find(
        (b) => b.textContent === "Run simulation",
      )?.disabled,
  );
  evidence.checks.push(
    "An invalid simulation link shows a recoverable error without starting a job",
  );
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(base + "/");
  await page
    .getByRole("button", { name: "Open navigation", exact: true })
    .click();
  for (const name of ["Start", "Simulate", "Train", "Runs", "Library"])
    await page
      .getByRole("navigation", { name: "Application", exact: true })
      .getByRole("link", { name, exact: true })
      .waitFor({ state: "visible" });
  assert(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  await page.screenshot({ path: output + ".mobile.png", fullPage: true });
  evidence.checks.push(
    "Mobile navigation has five destinations without horizontal overflow",
  );
  assert.deepEqual(errors, []);
  evidence.status = "passed";
} finally {
  evidence.page_errors = errors;
  await writeFile(output, JSON.stringify(evidence, null, 2) + "\n");
  await browser.close();
}
console.log(
  "First-run native simulation, playback, navigation and legacy links passed",
);
