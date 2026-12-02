// Built Help page and real shared-format API; no fixture routes or execution jobs.
import assert from "node:assert/strict";
import { mkdir, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { chromium } from "playwright";

const base = process.env.ROBOGOGOGO_GUI_BASE_URL ?? "http://127.0.0.1:8765";
const output =
  process.env.ROBOGOGOGO_TEST_OUTPUT ?? "../runs/data-standard/browser.json";
await mkdir(dirname(output), { recursive: true });
const browser = await chromium.launch({
  headless: true,
  executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE,
  args: ["--no-sandbox"],
});
const errors = [];
const evidence = { status: "failed", checks: [] };
try {
  for (const width of [1600, 390]) {
    const page = await browser.newPage({ viewport: { width, height: 1000 } });
    page.setDefaultTimeout(90000);
    page.on("pageerror", (error) => errors.push(error.message));
    await page.goto(base + "/help/#data-formats");
    const response = await page.request.get(base + "/api/workbench/formats");
    assert.equal(response.status(), 200);
    const catalog = await response.json();
    assert(catalog.standard.reference.endsWith("/docs/data-standard.md"));
    const section = page.locator("#data-formats");
    await section
      .getByRole("columnheader", { name: "Contract owner", exact: true })
      .waitFor();
    const rows = section.locator("tbody tr");
    await rows.nth(catalog.formats.length - 1).waitFor();
    assert.equal(await rows.count(), catalog.formats.length);
    for (const format of catalog.formats) {
      const row = rows.filter({
        has: page.getByRole("rowheader", { name: format.name, exact: false }),
      });
      assert.equal(await row.count(), 1, format.id);
      await row
        .getByRole("cell", {
          name: catalog.components[format.schema_owner].name,
          exact: true,
        })
        .waitFor();
      assert((await row.innerText()).includes(format.load));
    }
    assert.equal(
      await section.getByText("Format-specific", { exact: true }).count(),
      0,
    );
    assert(
      await section
        .getByRole("link", {
          name: "Shared data standard and project responsibilities",
          exact: true,
        })
        .isVisible(),
    );
    assert(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth + 1,
      ),
    );
    await page.screenshot({ path: output + `.${width}.png`, fullPage: true });
    evidence.checks.push({
      width,
      formats: catalog.formats.length,
      owners_resolved: true,
      page_overflow: false,
    });
    await page.close();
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
console.log(JSON.stringify(evidence, null, 2));
