// Completed native recordings through the built UI and actual frame API.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { chromium } from "playwright";

const base = process.env.ROBOGOGOGO_GUI_BASE_URL ?? "http://127.0.0.1:8765";
const jobs = process.env.ROBOGOGOGO_TEST_JOB_IDS?.split(",").filter(Boolean);
assert(jobs?.length, "Set ROBOGOGOGO_TEST_JOB_IDS to completed native job IDs");
const output =
  process.env.ROBOGOGOGO_TEST_OUTPUT ??
  "../runs/platform-audit/native-playback-browser.json";
await mkdir(dirname(output), { recursive: true });
const browser = await chromium.launch({
  headless: true,
  executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE,
  args: ["--no-sandbox"],
});
const page = await browser.newPage({ viewport: { width: 1600, height: 1100 } });
page.setDefaultTimeout(90000);
const errors = [];
page.on("pageerror", (error) => errors.push(error.message));
const evidence = { status: "failed", jobs: [] };
try {
  for (const id of jobs) {
    const response = await page.request.get(base + "/api/workbench/jobs/" + id);
    assert.equal(response.status(), 200);
    assert.equal((await response.json()).status, "succeeded");
    await page.goto(base + "/workbench/?job=" + id);
    const range = page.getByLabel("Robot recording frame", { exact: true });
    const image = page.getByTestId("robot-camera-frame");
    await range.waitFor();
    const max = Number(await range.getAttribute("max"));
    assert(max > 2, "Use a full native rollout to validate playback");
    const frames = [];
    for (const index of [0, Math.floor(max / 2), max]) {
      await range.fill(String(index));
      await page.waitForFunction(
        (index) =>
          Number(
            document
              .querySelector('[data-testid="robot-camera-frame"]')
              ?.getAttribute("data-step"),
          ) === index,
        index,
      );
      const camera = page.getByLabel("Robot camera", { exact: true });
      const options = (await camera.count())
        ? await camera
            .locator("option")
            .evaluateAll((options) => options.map((option) => option.value))
        : [null];
      for (const name of options) {
        if (name) await camera.selectOption(name);
        await page.waitForFunction(() => {
          const image = document.querySelector(
            '[data-testid="robot-camera-frame"]',
          );
          return image?.complete && image.naturalWidth > 0;
        });
        frames.push({
          index,
          camera: name,
          sha256: createHash("sha256")
            .update(await image.getAttribute("src"))
            .digest("hex"),
        });
      }
      assert.equal(
        await page.getByTestId("recording-frame-position").innerText(),
        `${index}/${max}`,
      );
    }
    assert(
      new Set(frames.map((frame) => frame.sha256)).size > 1,
      "Camera pixels must change across the rollout",
    );
    await range.fill("0");
    await page.waitForFunction(
      () =>
        document
          .querySelector('[data-testid="robot-camera-frame"]')
          ?.getAttribute("data-step") === "0",
    );
    await page.evaluate(() => {
      window.nativePlaybackAudit = {
        missingImages: 0,
        emptyPositions: 0,
        steps: [],
      };
      window.nativePlaybackTimer = setInterval(() => {
        const audit = window.nativePlaybackAudit;
        const image = document.querySelector(
          '[data-testid="robot-camera-frame"]',
        );
        const position = document.querySelector(
          '[data-testid="recording-frame-position"]',
        );
        if (!image?.getAttribute("src")) audit.missingImages++;
        if (!position?.textContent?.trim()) audit.emptyPositions++;
        const step = Number(image?.getAttribute("data-step"));
        if (audit.steps.at(-1) !== step) audit.steps.push(step);
      }, 20);
    });
    await page
      .getByRole("button", { name: "Play recording", exact: true })
      .click();
    await page.waitForFunction(
      () =>
        Number(
          document
            .querySelector('[data-testid="robot-camera-frame"]')
            ?.getAttribute("data-step"),
        ) >= 8,
    );
    await page
      .getByRole("button", { name: "Pause recording", exact: true })
      .click();
    const playback = await page.evaluate(() => {
      clearInterval(window.nativePlaybackTimer);
      return window.nativePlaybackAudit;
    });
    assert.equal(playback.missingImages, 0);
    assert.equal(playback.emptyPositions, 0);
    assert(playback.steps.length >= 3);
    assert(
      playback.steps.every(
        (step, index) => !index || step >= playback.steps[index - 1],
      ),
    );
    const record = { id, max, frames, playback, link: page.url() };
    evidence.jobs.push(record);
    await page.screenshot({ path: output + "." + id + ".png", fullPage: true });
    console.log(
      `Native playback passed: ${id}, ${max} steps, ${frames.length} camera samples`,
    );
  }
  assert.deepEqual(errors, []);
  evidence.status = "passed";
} catch (error) {
  evidence.error = String(error);
  throw error;
} finally {
  await writeFile(
    output,
    JSON.stringify({ ...evidence, page_errors: errors }, null, 2) + "\n",
  );
  await browser.close();
}
