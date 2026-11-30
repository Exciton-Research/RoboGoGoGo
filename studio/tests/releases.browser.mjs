// Run against a disposable workbench workspace and a prepared Lift release.
import assert from "node:assert/strict";
import { chromium } from "playwright";

const base = process.env.ROBOGOGOGO_GUI_BASE_URL;
const release = process.env.ROBOGOGOGO_TEST_RELEASE;
assert(
  base && release,
  "Set ROBOGOGOGO_GUI_BASE_URL and ROBOGOGOGO_TEST_RELEASE",
);
const browser = await chromium.launch({
  headless: true,
  ...(process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE
    ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE }
    : {}),
  args: ["--no-sandbox"],
});
const errors = [];
const page = await browser.newPage({ viewport: { width: 1600, height: 1100 } });
page.on("pageerror", (error) => errors.push(error.message));
try {
  await page.goto(base + "/models/");
  await page
    .getByRole("heading", { name: "Hugging Face model releases" })
    .waitFor();
  await page
    .getByLabel("Release source", { exact: true })
    .selectOption("local");
  await page.getByLabel("Release checkpoint", { exact: true }).fill(release);
  await page
    .getByRole("button", { name: "Inspect release", exact: true })
    .click();
  await page.getByText("Environment: Lift · Panda", { exact: true }).waitFor();
  await page
    .getByText(/Publisher-reported native task outcomes: 19\/20/)
    .waitFor();
  assert.equal(
    await page
      .getByRole("button", { name: "Add to model library", exact: true })
      .isEnabled(),
    true,
  );
  // A changed form must not import a stale inspection.
  await page.getByLabel("Release download budget").fill("3");
  assert.equal(
    await page
      .getByRole("button", { name: "Add to model library", exact: true })
      .isEnabled(),
    false,
  );
  await page.getByLabel("Release download budget").fill("2");
  await page
    .getByRole("button", { name: "Add to model library", exact: true })
    .click();
  await page
    .getByRole("button", { name: /^(Download model|Verify cached model)$/ })
    .first()
    .click();
  await page.getByText(/Download succeeded/).waitFor({ timeout: 30000 });
  await page.getByText("Local release:", { exact: false }).first().waitFor();
  await page.reload();
  await page
    .getByRole("button", { name: "Verify cached model", exact: true })
    .first()
    .waitFor();
  await page
    .getByRole("link", { name: "Open simulation workflow", exact: true })
    .first()
    .click();
  await page
    .getByText("Verified native model release", { exact: true })
    .first()
    .waitFor();
  const flow = page.locator(".react-flow__node");
  assert.equal(await flow.count(), 5);
  assert.equal(
    await flow.getByText("Zero actions · baseline", { exact: true }).count(),
    0,
  );
  assert.equal(errors.length, 0, errors.join("\n"));
  console.log(
    "Passed: release inspection, stale-form guard, real local download, persistent cache, generated native graph",
  );
} finally {
  await browser.close();
}
