// Actual built UI + local draft API, no fixture routes and no training jobs.
import assert from "node:assert/strict";
import { mkdir, writeFile } from "node:fs/promises";
import { chromium } from "playwright";
const base = process.env.ROBOGOGOGO_GUI_BASE_URL ?? "http://127.0.0.1:8765";
const output =
  process.env.ROBOGOGOGO_TEST_OUTPUT ??
  "../runs/platform-audit/location-browser.json";
const browser = await chromium.launch({
  headless: true,
  executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE,
  args: ["--no-sandbox"],
});
const page = await browser.newPage({ viewport: { width: 1600, height: 1100 } });
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
const evidence = { checks: [], status: "failed" };
const waitParam = async (key, value) =>
  page.waitForFunction(
    ([key, value]) => new URL(location.href).searchParams.get(key) === value,
    [key, value],
  );
try {
  await page.goto(base + "/workbench/?template=smolvla-libero");
  await waitParam("model", "smolvla-libero");
  await page
    .getByRole("combobox", { name: "Configure node", exact: true })
    .selectOption("model");
  await waitParam("node", "model");
  await page
    .getByRole("combobox", { name: "Policy model", exact: true })
    .selectOption("pi05-libero");
  await waitParam("model", "pi05-libero");
  const link = page.url();
  assert(new URL(link).searchParams.get("draft"));
  assert.equal(new URL(link).searchParams.get("backend"), "libero");
  evidence.checks.push(
    "Model and node selection update readable URL parameters",
  );
  await page.goBack();
  await waitParam("model", "smolvla-libero");
  await page.waitForFunction(
    () =>
      document.querySelector('[aria-label="Policy model"]')?.value ===
      "smolvla-libero",
  );
  await page.goForward();
  await waitParam("model", "pi05-libero");
  await page.waitForFunction(
    () =>
      document.querySelector('[aria-label="Policy model"]')?.value ===
      "pi05-libero",
  );
  evidence.checks.push(
    "Back and Forward restore model selection and inspector",
  );
  const clean = await browser.newContext();
  const reopened = await clean.newPage();
  await reopened.goto(link);
  await reopened
    .getByRole("combobox", { name: "Policy model", exact: true })
    .waitFor();
  assert.equal(
    await reopened
      .getByRole("combobox", { name: "Policy model", exact: true })
      .inputValue(),
    "pi05-libero",
  );
  assert.equal(
    await reopened
      .getByRole("combobox", { name: "Configure node", exact: true })
      .inputValue(),
    "model",
  );
  await reopened.reload();
  await reopened
    .getByRole("combobox", { name: "Policy model", exact: true })
    .waitFor();
  assert.equal(
    await reopened
      .getByRole("combobox", { name: "Policy model", exact: true })
      .inputValue(),
    "pi05-libero",
  );
  evidence.checks.push(
    "Copied link works in a fresh browser context and after reload",
  );
  await clean.close();
  const catalog = await (
    await page.request.get(base + "/api/workbench/catalog")
  ).json();
  const jobs = await (
    await page.request.get(base + "/api/workbench/jobs")
  ).json();
  const completed = jobs.find((j) => j.status === "succeeded");
  assert(completed);
  await page.goto(base + "/workbench/?job=" + completed.id);
  await waitParam("job", completed.id);
  await page.waitForFunction(() =>
    new URL(location.href).searchParams.has("draft"),
  );
  await page.reload();
  await page.locator(".react-flow__node").first().waitFor();
  assert.equal(new URL(page.url()).searchParams.get("job"), completed.id);
  evidence.checks.push("Run link restores the saved run graph after reload");
  evidence.model_link = link;
  evidence.run_link = page.url();
  evidence.catalog_presets = catalog.presets.length;
  await page.screenshot({ path: output + ".png", fullPage: true });
  assert.deepEqual(errors, []);
  evidence.status = "passed";
} catch (error) {
  evidence.error = String(error);
  throw error;
} finally {
  await mkdir(new URL(".", new URL(output, "file://" + process.cwd() + "/")), {
    recursive: true,
  });
  await writeFile(
    output,
    JSON.stringify({ ...evidence, page_errors: errors }, null, 2) + "\n",
  );
  await browser.close();
}
console.log(JSON.stringify(evidence, null, 2));
