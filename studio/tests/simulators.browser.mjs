import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { chromium } from "playwright";

const base = process.env.ROBOGOGOGO_GUI_BASE_URL;
const output = process.env.ROBOGOGOGO_TEST_OUTPUT;
assert(
  base && output,
  "Set a disposable native workbench URL and output record path",
);
const browser = await chromium.launch({
  headless: true,
  executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE,
  args: ["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"],
});
const page = await browser.newPage({ viewport: { width: 1600, height: 1100 } });
page.setDefaultTimeout(60000);
const errors = [];
page.on("pageerror", (error) => errors.push(error.message));
const checked = [];
try {
  let unavailable = true;
  await page.route("**/api/workbench/simulators", (route) =>
    unavailable
      ? route.fulfill({
          status: 503,
          json: { detail: "Native simulator fixture unavailable" },
        })
      : route.continue(),
  );
  await page.goto(base + "/simulators/");
  await page
    .getByRole("alert")
    .getByText("Native simulator fixture unavailable", { exact: true })
    .waitFor();
  unavailable = false;
  await page.getByRole("button", { name: "Retry", exact: true }).click();
  await page
    .getByRole("combobox", { name: "Robot category", exact: true })
    .selectOption("all");
  await page
    .getByRole("article", { name: "RaiSim2", exact: true })
    .getByText("User-installed licensed SDK", { exact: true })
    .waitFor();
  const inventory = await (
    await page.request.get(base + "/api/workbench/simulators")
  ).json();
  const sceneCount = inventory.simulators.reduce(
    (count, simulator) => count + simulator.scenes.length,
    0,
  );
  await page
    .getByText(
      `${inventory.simulators.length} backends · ${sceneCount} configured scenes`,
      { exact: true },
    )
    .waitFor();
  await page.getByRole("link", { name: "Simulators", exact: true }).waitFor();
  for (const [name, preset] of [
    ["Genesis World", "genesis-panda"],
    ["DeepMind Control Suite", "dm-quadruped-walk"],
    ["MetaWorld", "metaworld-door-open"],
    ["Gymnasium-Robotics", "robotics-handreach"],
    ["MuJoCo Playground", "playground-so101"],
  ]) {
    await page.goto(base + "/simulators/");
    await page
      .getByRole("combobox", { name: "Robot category", exact: true })
      .selectOption("all");
    const card = page.getByRole("article", { name, exact: true });
    await card.getByRole("heading", { name, exact: true }).waitFor();
    await card
      .getByRole("combobox", { name: `${name} scene`, exact: true })
      .selectOption(preset);
    const image = card.getByRole("img");
    await image.waitFor();
    await image.evaluate((img) => img.decode());
    assert.equal(await image.evaluate((img) => img.naturalWidth), 480);
    await card
      .getByRole("link", { name: `Open ${name} scene`, exact: true })
      .click();
    await page
      .getByLabel("Selected robot control", { exact: true })
      .getByText("Motion check · scripted movement", { exact: true })
      .waitFor();
    await page.getByRole("button", { name: "Validate", exact: true }).click();
    await page
      .getByText("Connections and settings are valid. Ready to run.", {
        exact: true,
      })
      .waitFor();
    checked.push({ name, preset });
  }
  await page.goto(base + "/workbench/?preset=metaworld-button-press-topdown");
  await page.getByRole("button", { name: "Validate", exact: true }).click();
  await page
    .getByText("Connections and settings are valid. Ready to run.", {
      exact: true,
    })
    .waitFor();
  const submitted = page.waitForResponse(
    (response) =>
      response.url().endsWith("/api/workbench/jobs") &&
      response.request().method() === "POST",
  );
  await page
    .getByRole("button", { name: "Run motion check", exact: true })
    .click();
  const submission = await submitted;
  assert.equal(submission.status(), 202);
  const job = await submission.json();
  let completed;
  const deadline = Date.now() + 240000;
  while (Date.now() < deadline) {
    const result = await page.request.get(
      `${base}/api/workbench/jobs/${job.id}`,
    );
    completed = await result.json();
    if (["succeeded", "failed", "cancelled"].includes(completed.status)) break;
    await page.waitForTimeout(100);
  }
  assert.equal(completed?.status, "succeeded", JSON.stringify(completed));
  const episodes = await (
    await page.request.get(`${base}/api/workbench/jobs/${job.id}/recordings`)
  ).json();
  assert.equal(episodes.length, 1);
  assert.equal(episodes[0].steps, 400);
  assert.equal(typeof episodes[0].success, "boolean");
  const scene = await (
    await page.request.get(`${base}/api/workbench/jobs/${job.id}/scene`)
  ).json();
  await page.goto(`${base}/workbench/?job=${job.id}`);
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
  const frames = [];
  for (const index of [0, 200, 400]) {
    await range.fill(String(index));
    await page.waitForFunction(
      (index) =>
        document
          .querySelector('[data-testid="robot-camera-frame"]')
          ?.getAttribute("data-step") === String(index),
      index,
    );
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
      `${index}/400`,
    );
    frames.push({
      index,
      sha256: createHash("sha256")
        .update(
          await page.getByTestId("robot-camera-frame").getAttribute("src"),
        )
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
  assert.deepEqual(errors, []);
  const evidence = {
    checked,
    job: job.id,
    steps: 400,
    success: episodes[0].success,
    frames,
    browser_errors: errors,
    checks: [
      "simulator_api_error_and_retry",
      "licensed_sdk_label",
      "five_native_backend_scene_links",
      "real_camera_previews",
      "native_400_step_metaworld_workflow",
      "first_middle_last_recording_frames",
      "playback_advances",
    ],
  };
  await mkdir(dirname(output), { recursive: true });
  await writeFile(output, JSON.stringify(evidence, null, 2) + "\n");
  console.log(JSON.stringify(evidence, null, 2));
} finally {
  await browser.close();
}
