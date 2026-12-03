// Real local training -> Models -> native simulation -> recorded camera playback.
import assert from "node:assert/strict";
import { mkdir, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { chromium } from "playwright";

const base = process.env.ROBOGOGOGO_GUI_BASE_URL;
assert(
  base,
  "Set ROBOGOGOGO_GUI_BASE_URL to a test workbench with completed training runs",
);
const target =
  process.env.ROBOGOGOGO_TEST_TRAINED_NAME ?? "Lift · trained candidate 00";
const output =
  process.env.ROBOGOGOGO_TEST_OUTPUT ??
  "../runs/trained-policy-ux/browser-check.json";
await mkdir(dirname(output), { recursive: true });
const browser = await chromium.launch({
  headless: true,
  ...(process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE
    ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE }
    : {}),
  args: ["--no-sandbox"],
});
const page = await browser.newPage({ viewport: { width: 1600, height: 1100 } });
const errors = [];
page.on("pageerror", (error) => errors.push(error.message));
const evidence = {
  schema: "robogogogo-trained-policy-browser-v1",
  status: "failed",
  target,
  base,
};
const api = async (path) => {
  const response = await page.request.get(base + "/api/workbench" + path);
  assert.equal(response.status(), 200, await response.text());
  return response.json();
};
try {
  await page.goto(base + "/models/");
  const panel = page.locator("#trained-locally");
  await panel
    .getByRole("heading", { name: "Saved trained policies", exact: true })
    .waitFor();
  const card = panel
    .getByTestId("trained-policy-card")
    .filter({ has: page.getByRole("heading", { name: target, exact: true }) });
  await card.getByText("100 updates · seed 1", { exact: true }).waitFor();
  await card.getByText("Panda · Lift", { exact: true }).waitFor();
  evidence.discovered = await api("/trained-policies");
  await page.screenshot({ path: output + ".models.png", fullPage: true });
  await card
    .getByRole("button", { name: "Open in workbench", exact: true })
    .click();
  await page.waitForURL(/\/workbench\/\?policy=/, { timeout: 90000 });
  await page.locator(".react-flow__node").first().waitFor();
  const importedId = new URL(page.url()).searchParams.get("policy");
  const imported = await api(`/policies/${importedId}`);
  const policy = imported.graph.nodes.find((node) => node.type === "policy");
  assert(policy.parameters.command.at(-1).includes("candidate-00-train"));
  assert.deepEqual(
    imported.graph.nodes.find((node) => node.type === "task").parameters.config
      .robots,
    ["Panda"],
  );
  assert.equal(imported.graph.nodes.length, 5);
  evidence.saved_binding = imported.graph;
  await page.goto(base + "/models/");
  await card
    .getByRole("button", { name: "Run simulation", exact: true })
    .click();
  await page.waitForURL(/\/(?:workbench|simulate)\/\?job=/, { timeout: 90000 });
  const id = new URL(page.url()).searchParams.get("job");
  evidence.job_id = id;
  let job;
  const deadline = Date.now() + 600000;
  while (Date.now() < deadline) {
    job = await api(`/jobs/${id}`);
    if (!["queued", "running"].includes(job.status)) break;
    console.log(`Native trained-policy job ${id}: ${job.status}`);
    await page.waitForTimeout(5000);
  }
  assert.equal(
    job.status,
    "succeeded",
    job.error ?? "Native simulation did not finish",
  );
  evidence.job = job;
  const recordings = await api(`/jobs/${id}/recordings`);
  assert.equal(recordings.length, 1);
  assert.equal(recordings[0].success, true);
  evidence.recordings = recordings;
  const position = page.getByTestId("recording-frame-position");
  const play = page.getByRole("button", {
    name: "Play recording",
    exact: true,
  });
  await play.waitFor({ timeout: 30000 });
  await play.click();
  await page.waitForFunction(() => {
    const text = document.querySelector(
      '[data-testid="recording-frame-position"]',
    )?.textContent;
    return Number(text?.split("/")[0] ?? 0) > 0;
  });
  const pause = page.getByRole("button", {
    name: "Pause recording",
    exact: true,
  });
  if (await pause.isVisible()) await pause.click();
  const slider = page.getByRole("slider", { name: "Robot recording frame" });
  await slider.focus();
  await slider.press("End");
  await page.waitForFunction(
    (steps) =>
      document.querySelector('[data-testid="recording-frame-position"]')
        ?.textContent === `${steps}/${steps}`,
    recordings[0].steps,
  );
  assert.equal(
    await position.innerText(),
    `${recordings[0].steps}/${recordings[0].steps}`,
  );
  const camera = page.locator('img[alt*="native"]');
  await camera.waitFor();
  assert(await camera.evaluate((img) => img.complete && img.naturalWidth > 0));
  await camera.screenshot({ path: output + ".camera.png" });
  await page.screenshot({ path: output + ".playback.png", fullPage: true });
  evidence.playback_last_frame = await position.innerText();
  assert.deepEqual(errors, []);
  evidence.status = "passed";
  console.log(
    "Passed: automatic discovery, correct trained checkpoint, saved robot/environment, one-click native run and browser playback",
  );
} catch (error) {
  evidence.error = String(error);
  throw error;
} finally {
  evidence.page_errors = errors;
  await writeFile(output, JSON.stringify(evidence, null, 2) + "\n");
  await browser.close();
}
