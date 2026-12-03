import assert from "node:assert/strict";
import { chromium } from "playwright";
const base = process.env.ROBOGOGOGO_GUI_BASE_URL;
assert(base, "Set ROBOGOGOGO_GUI_BASE_URL");
const browser = await chromium.launch({
  headless: true,
  ...(process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE
    ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE }
    : {}),
  args: ["--no-sandbox", "--disable-dev-shm-usage"],
});
const page = await browser.newPage();
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
try {
  await page.goto(base + "/models/?train=kinova-groceries&algorithm=tdmpc2");
  await page
    .getByRole("button", { name: "Continue to training plan", exact: true })
    .click();
  await page.getByText("Advanced settings", { exact: true }).click();
  const algorithm = page.getByLabel("Learning algorithm", { exact: true });
  await page.waitForFunction(
    () =>
      document.querySelector('select[aria-label="Learning algorithm"]')
        ?.value === "tdmpc2",
  );
  assert.equal(
    await page.getByLabel("Simulation workers", { exact: true }).inputValue(),
    "1",
  );
  assert(
    await page
      .getByLabel("Use physical observations", { exact: true })
      .isChecked(),
  );
  await algorithm.selectOption("sac");
  assert.equal(new URL(page.url()).searchParams.get("algorithm"), "sac");
  await algorithm.selectOption("tdmpc2");
  assert.equal(new URL(page.url()).searchParams.get("algorithm"), "tdmpc2");
  await page.reload();
  await page.waitForFunction(
    () =>
      document.querySelector('select[aria-label="Learning algorithm"]')
        ?.value === "tdmpc2",
  );
  await page.getByRole("button", { name: /Choose a task/ }).click();
  assert.equal(
    await page.getByLabel("Online training task", { exact: true }).inputValue(),
    "kinova-groceries",
  );
  assert.deepEqual(errors, []);
  console.log("Physical training controls and algorithm URL reload passed");
} finally {
  await browser.close();
}
