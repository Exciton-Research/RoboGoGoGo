import assert from "node:assert/strict";
import { chromium } from "playwright";

const base = process.env.ROBOGOGOGO_GUI_BASE_URL;
const source = process.env.ROBOGOGOGO_TEST_PACKAGE;
assert(
  base && source,
  "Set a disposable workbench URL and ROBOGOGOGO_TEST_PACKAGE",
);
const browser = await chromium.launch({
  headless: true,
  ...(process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE
    ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE }
    : {}),
  args: ["--no-sandbox"],
});
const page = await browser.newPage({ viewport: { width: 1600, height: 1100 } });
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
try {
  await page.goto(base + "/packages/");
  await page
    .getByRole("heading", {
      name: "Install and share robotics experiments.",
      exact: true,
    })
    .waitFor();
  await page.getByLabel("Package path", { exact: true }).fill(source);
  await page
    .getByRole("button", { name: "Verify and install package", exact: true })
    .click();
  await page
    .getByText("Installed example/lift-demo 0.1.0", { exact: true })
    .waitFor();
  const cards = page
    .locator("article")
    .filter({ hasText: "example/lift-demo" });
  await cards
    .getByRole("link", { name: "Export portable ZIP", exact: true })
    .waitFor();
  await cards
    .getByRole("link", { name: "Open package workflow", exact: true })
    .click();
  await page
    .locator(".react-flow__node")
    .filter({ hasText: "Verified native model release" })
    .waitFor();
  assert.equal(await page.locator(".react-flow__node").count(), 5);
  await page.waitForFunction(() =>
    Object.values(localStorage).some((v) => {
      try {
        return !!JSON.parse(v)?.package_lock;
      } catch {
        return false;
      }
    }),
  );
  const draft = await page.evaluate(() =>
    Object.values(localStorage)
      .filter((v) => typeof v === "string")
      .map((v) => {
        try {
          return JSON.parse(v);
        } catch {
          return null;
        }
      })
      .find((v) => v?.package_lock),
  );
  assert(
    draft?.package_lock?.packages.some((p) => p.id === "example/lift-demo"),
    "Editor must preserve package provenance in its saved draft",
  );
  assert.equal(errors.length, 0, errors.join("\n"));
  console.log(
    "Passed: package GUI install, portable export link, native workflow loading, package-lock preservation",
  );
} finally {
  await browser.close();
}
