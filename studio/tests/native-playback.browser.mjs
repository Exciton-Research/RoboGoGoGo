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
const extraArgs = JSON.parse(process.env.PLAYWRIGHT_CHROMIUM_ARGS ?? "[]");
assert(
  Array.isArray(extraArgs) &&
    extraArgs.every((value) => typeof value === "string"),
);
const maxVariation = process.env.ROBOGOGOGO_TEST_MAX_SPATIAL_VARIATION
  ? Number(process.env.ROBOGOGOGO_TEST_MAX_SPATIAL_VARIATION)
  : null;
assert(
  maxVariation === null || (Number.isFinite(maxVariation) && maxVariation > 0),
);
const browser = await chromium.launch({
  headless: true,
  executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE,
  args: ["--no-sandbox", ...extraArgs],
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
    // A late initial scene response must settle before the first seek. Filling
    // an already-zero range before that response does not dispatch a change.
    const initialScene = page.waitForResponse(
      (response) =>
        response.url().includes(`/api/workbench/jobs/${id}/scene`) &&
        response.status() === 200,
    );
    await page.goto(base + "/workbench/?job=" + id);
    const scene = await (await initialScene).json();
    assert(scene.available, "Completed native job must have an initial scene");
    await page.waitForFunction(
      (step) =>
        document
          .querySelector('[data-testid="robot-camera-frame"]')
          ?.getAttribute("data-step") === String(step),
      scene.observation.step,
    );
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
        const spatialVariation = await image.evaluate((element) => {
          const canvas = document.createElement("canvas");
          canvas.width = element.naturalWidth;
          canvas.height = element.naturalHeight;
          const context = canvas.getContext("2d");
          context.drawImage(element, 0, 0);
          const pixels = context.getImageData(
            0,
            0,
            canvas.width,
            canvas.height,
          ).data;
          let difference = 0;
          for (let y = 0; y < canvas.height; y++) {
            for (let x = 1; x < canvas.width; x++) {
              const offset = (y * canvas.width + x) * 4;
              for (let channel = 0; channel < 3; channel++)
                difference += Math.abs(
                  pixels[offset + channel] - pixels[offset - 4 + channel],
                );
            }
          }
          return difference / ((canvas.width - 1) * canvas.height * 3);
        });
        // Optional controlled-scene gate; no universal image-quality threshold.
        if (maxVariation !== null)
          assert(
            spatialVariation < maxVariation,
            `Noisy camera pixels at frame ${index}`,
          );
        frames.push({
          index,
          camera: name,
          spatialVariation,
          sha256: createHash("sha256")
            .update(await image.getAttribute("src"))
            .digest("hex"),
        });
      }
      await page.waitForFunction(
        ({ index, max }) =>
          document.querySelector('[data-testid="recording-frame-position"]')
            ?.innerText === `${index}/${max}`,
        { index, max },
      );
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
