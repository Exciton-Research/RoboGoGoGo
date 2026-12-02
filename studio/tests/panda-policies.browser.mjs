// Native pretrained policies from Models through real execution and playback.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { chromium } from "playwright";

const base = process.env.ROBOGOGOGO_GUI_BASE_URL;
assert(base, "Set a disposable workbench URL with the sb3-panda runtime ready");
const output = process.env.ROBOGOGOGO_TEST_OUTPUT;
assert(output, "Set ROBOGOGOGO_TEST_OUTPUT for the native validation record");
const browser = await chromium.launch({
  headless: true,
  executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE,
  args: ["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"],
});
const page = await browser.newPage({ viewport: { width: 1600, height: 1100 } });
page.setDefaultTimeout(60000);
const errors = [];
page.on("pageerror", (error) => errors.push(error.message));
const evidence = { jobs: [], browser_errors: errors };
try {
  for (const [id, task, seed] of [
    ["sb3-panda-push", "Push", 0],
    ["sb3-panda-pick-place", "Pick and place", 3],
  ]) {
    await page.goto(base + "/models/");
    const card = page.getByRole("article").filter({
      has: page.getByRole("heading", {
        name: `RL Zoo TQC · Panda ${task}`,
        exact: true,
      }),
    });
    await card.getByText("CPU; no GPU required", { exact: true }).waitFor();
    await card
      .getByRole("link", { name: "Use model workflow", exact: true })
      .click();
    await page.waitForURL(`**/workbench/?template=${id}*`);
    const control = page.getByLabel("Selected robot control", { exact: true });
    await control
      .getByText("RL Zoo TQC · numeric-goal Panda policy", { exact: true })
      .waitFor();
    assert.match(await control.innerText(), /RGB.*inspection/);
    assert.match(await control.innerText(), /50 steps/);
    assert(!/OpenVLA/.test(await control.innerText()));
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
      .getByRole("button", { name: "Run workflow", exact: true })
      .click();
    const response = await submitted;
    assert.equal(response.status(), 202);
    const job = await response.json();
    const deadline = Date.now() + 180000;
    let completed;
    while (Date.now() < deadline) {
      const status = await page.request.get(
        `${base}/api/workbench/jobs/${job.id}`,
      );
      assert.equal(status.status(), 200);
      completed = await status.json();
      if (["succeeded", "failed", "cancelled"].includes(completed.status))
        break;
      await page.waitForTimeout(100);
    }
    assert.equal(completed?.status, "succeeded", JSON.stringify(completed));
    const recordings = await (
      await page.request.get(`${base}/api/workbench/jobs/${job.id}/recordings`)
    ).json();
    assert.equal(recordings.length, 1);
    assert.equal(recordings[0].seed, seed);
    assert.equal(recordings[0].success, true);
    const initial = page.waitForResponse(
      (r) =>
        r.url().includes(`/api/workbench/jobs/${job.id}/scene`) &&
        r.status() === 200,
    );
    await page.goto(`${base}/workbench/?job=${job.id}`);
    const scene = await (await initial).json();
    assert(scene.available);
    await page.waitForFunction(
      (step) =>
        document
          .querySelector('[data-testid="robot-camera-frame"]')
          ?.getAttribute("data-step") === String(step),
      scene.observation.step,
    );
    const range = page.getByLabel("Robot recording frame", { exact: true });
    await range.waitFor();
    const max = Number(await range.getAttribute("max"));
    assert(max >= 8 && max <= 50);
    const frames = [];
    for (const index of [0, Math.floor(max / 2), max]) {
      await range.fill(String(index));
      await page.waitForFunction(
        (index) =>
          document
            .querySelector('[data-testid="robot-camera-frame"]')
            ?.getAttribute("data-step") === String(index),
        index,
      );
      const image = page.getByTestId("robot-camera-frame");
      await page.waitForFunction(() => {
        const image = document.querySelector(
          '[data-testid="robot-camera-frame"]',
        );
        return (
          image?.complete &&
          image.naturalWidth === 480 &&
          image.naturalHeight === 320
        );
      });
      assert.equal(
        await page.getByTestId("recording-frame-position").innerText(),
        `${index}/${max}`,
      );
      frames.push({
        index,
        sha256: createHash("sha256")
          .update(await image.getAttribute("src"))
          .digest("hex"),
      });
    }
    assert(new Set(frames.map((f) => f.sha256)).size > 1);
    await range.fill("0");
    await page.waitForFunction(
      () =>
        document
          .querySelector('[data-testid="robot-camera-frame"]')
          ?.getAttribute("data-step") === "0",
    );
    await page
      .getByRole("button", { name: "Play recording", exact: true })
      .click();
    await page.waitForFunction(
      () =>
        Number(
          document
            .querySelector('[data-testid="robot-camera-frame"]')
            ?.getAttribute("data-step"),
        ) >= 5,
    );
    evidence.jobs.push({
      recipe: id,
      job: job.id,
      seed,
      success: true,
      steps: max,
      frames,
    });
  }
  assert.deepEqual(errors, []);
  evidence.checks = [
    "models_to_matching_workflow",
    "numeric_goal_control_scope",
    "cpu_native_execution",
    "seed_3_elevated_pick_place",
    "first_middle_last_480x320_rgb",
    "playback_advances",
  ];
  await mkdir(dirname(output), { recursive: true });
  await writeFile(output, JSON.stringify(evidence, null, 2) + "\n");
  console.log(JSON.stringify(evidence, null, 2));
} finally {
  await browser.close();
}
