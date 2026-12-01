import assert from "node:assert/strict";
import fs from "node:fs/promises";
import { chromium } from "playwright";

const base = process.env.ROBOGOGOGO_GUI_BASE_URL;
const source = process.env.ROBOGOGOGO_TEST_BUNDLE;
assert(
  base && source,
  "Set a disposable workbench URL and ROBOGOGOGO_TEST_BUNDLE",
);
const browser = await chromium.launch({
  headless: true,
  ...(process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE
    ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE }
    : {}),
  args: ["--no-sandbox"],
});
const errors = [];
try {
  const page = await browser.newPage({
    acceptDownloads: true,
    viewport: { width: 1440, height: 1000 },
  });
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto(base + "/packages/");
  await page.getByLabel("Package path", { exact: true }).fill(source);
  await page
    .getByRole("button", { name: "Verify and install package", exact: true })
    .click();
  await page
    .getByText("Installed example/pendulum-workflow 0.1.0", { exact: true })
    .waitFor();
  for (const identity of [
    "pendulum-environment",
    "zero-policy",
    "pendulum-pipeline",
    "pendulum-workflow",
  ]) {
    assert.equal(
      await page
        .locator("article code")
        .filter({ hasText: `example/${identity}` })
        .count(),
      1,
    );
  }
  const card = page
    .locator("article")
    .filter({ hasText: "example/pendulum-workflow" });
  const downloadEvent = page.waitForEvent("download");
  await card
    .getByRole("link", { name: "Export with dependencies", exact: true })
    .click();
  const download = await downloadEvent;
  assert(download.suggestedFilename().endsWith("-bundle.zip"));
  assert((await fs.stat(await download.path())).size > 0);
  await card
    .getByRole("link", { name: "Open package workflow", exact: true })
    .click();
  await page.locator(".react-flow__node").first().waitFor();
  for (const id of [
    "experiment__task",
    "experiment__policy",
    "experiment__simulate",
    "inspect",
  ]) {
    await page.locator(`.react-flow__node[data-id="${id}"]`).waitFor();
  }
  await page.waitForFunction(() =>
    Object.values(localStorage).some((value) => {
      try {
        return JSON.parse(value)?.package_lock?.packages?.length === 4;
      } catch {
        return false;
      }
    }),
  );
  assert.deepEqual(errors, []);
  console.log(
    "Passed: one-step bundle import, four unique components, dependency export download, composed graph and exact saved lock",
  );
} finally {
  await browser.close();
}
