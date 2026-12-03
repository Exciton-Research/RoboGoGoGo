// Built UI and real workspace APIs. Does not install runtimes or start physics.
import assert from "node:assert/strict";
import { mkdir, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { chromium } from "playwright";

const base = process.env.ROBOGOGOGO_GUI_BASE_URL;
const output = process.env.ROBOGOGOGO_TEST_OUTPUT;
assert(
  base && output,
  "Set a disposable workbench URL and evidence output path",
);
const browser = await chromium.launch({
  headless: true,
  executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE,
  args: ["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu"],
});
const errors = [];
const checks = [];
let passed = false;
const page = await browser.newPage({ viewport: { width: 1600, height: 1100 } });
page.setDefaultTimeout(60000);
page.on("pageerror", (error) => errors.push(error.message));
try {
  const previousJobs = (
    await (await page.request.get(base + "/api/workbench/jobs")).json()
  )
    .map((j) => j.id)
    .sort();
  const control = page.getByLabel("Selected robot control", { exact: true });
  const motion = control.getByText("Motion check · scripted movement", {
    exact: true,
  });
  await page.goto(base + "/workbench/");
  await motion.waitFor();
  await page
    .getByRole("combobox", { name: "Configure node", exact: true })
    .selectOption("task");
  const taskChoices = await page
    .getByRole("combobox", { name: "Task preset", exact: true })
    .locator("option")
    .allTextContents();
  assert.equal(taskChoices.length, 102);
  assert(
    !taskChoices.some((label) =>
      /control suite|cheetah|hopper|humanoid|quadruped|walker|antmaze|anymal|drone/i.test(
        label,
      ),
    ),
  );
  checks.push(
    "Workbench task picker contains manipulation scenes and no retired locomotion presets",
  );

  await page.getByRole("button", { name: "Validate", exact: true }).click();
  await page
    .getByText("Connections and settings are valid. Ready to run.", {
      exact: true,
    })
    .waitFor();
  assert.equal(
    await page
      .getByRole("button", { name: "Run motion check", exact: true })
      .count(),
    1,
  );
  checks.push(
    "New browser starts with a valid motion workflow, without a GPU model",
  );

  await page.goto(base + "/simulators/");
  const search = page.getByRole("searchbox", {
    name: "Search simulators and scenes",
  });
  assert.equal(
    await page
      .getByRole("combobox", { name: "Robot category", exact: true })
      .inputValue(),
    "arms",
  );
  await page
    .getByText("8 backends · 90 matching scenes", { exact: true })
    .waitFor();
  checks.push(
    "Robot arms are the default view, with 90 scenes across eight backends",
  );

  await page
    .getByRole("combobox", { name: "Robot category", exact: true })
    .selectOption("all");
  await page
    .getByText("9 backends · 101 configured scenes", { exact: true })
    .waitFor();

  for (const removed of [
    "acrobot",
    "drone",
    "cheetah",
    "hopper",
    "walker",
    "quadruped",
    "control suite",
    "antmaze",
    "anymal",
    "raisim",
  ]) {
    await search.fill(removed);
    await page
      .getByText("No simulators match your search.", { exact: true })
      .waitFor();
  }
  checks.push("Retired Control Suite, locomotion, maze and drone scenes do not appear");
  await search.fill("metaworld door open");
  await page
    .getByText("1 backend · 1 matching scene", { exact: true })
    .waitFor();
  const meta = page.getByRole("article", { name: "MetaWorld", exact: true });
  const select = meta.getByRole("combobox");
  assert.equal(await select.inputValue(), "metaworld-door-open");
  assert.equal(await select.locator("option").count(), 1);
  await meta.getByRole("img").evaluate((image) => image.decode());
  assert(
    (await meta.getByRole("img").getAttribute("src")).includes(
      "metaworld-door-open",
    ),
  );
  await meta
    .getByRole("link", { name: "Open MetaWorld scene", exact: true })
    .click();
  await motion.waitFor();
  await page.waitForFunction(
    () => new URL(location.href).searchParams.get("task") === "door-open-v3",
  );
  await page.waitForFunction(() =>
    new URL(location.href).searchParams.has("draft"),
  );
  const saved = page.url();
  await page.goto(base + "/workbench/");
  await motion.waitFor();
  await page.waitForFunction(
    () => new URL(location.href).searchParams.get("task") === "door-open-v3",
  );
  assert.equal(
    new URL(page.url()).searchParams.get("draft"),
    new URL(saved).searchParams.get("draft"),
  );
  checks.push(
    "Task search selects the matching preview, dropdown and restorable workflow",
  );
  checks.push(
    "Returning without a query restores the existing draft instead of the starter",
  );

  await page.goto(base + "/simulators/");
  await page
    .getByRole("combobox", { name: "Robot category", exact: true })
    .selectOption("dexterity");
  await search.fill("handreach");
  await page
    .getByText("1 backend · 1 matching scene", { exact: true })
    .waitFor();
  assert.equal(
    await page.getByRole("article").getByRole("combobox").inputValue(),
    "robotics-handreach",
  );
  await search.fill("no-such-native-task");
  await page
    .getByText("No simulators match your search.", { exact: true })
    .waitFor();
  await search.fill("");
  await page
    .getByRole("combobox", { name: "Robot category", exact: true })
    .selectOption("all");
  await page
    .getByText("9 backends · 101 configured scenes", { exact: true })
    .waitFor();
  checks.push(
    "Exact task, empty-result and cleared searches retain correct scene counts",
  );

  for (const width of [1600, 1000, 390]) {
    await page.setViewportSize({ width, height: 1100 });
    const dimensions = await page.evaluate(() => ({
      width: innerWidth,
      scroll: document.documentElement.scrollWidth,
    }));
    assert(
      dimensions.scroll <= dimensions.width + 1,
      JSON.stringify(dimensions),
    );
    checks.push(
      `Simulator selection has no horizontal page overflow at ${width}px`,
    );
  }
  await page.setViewportSize({ width: 1600, height: 1100 });
  await page.goto(base + "/workbench/?template=vla");
  await control
    .getByText("OpenVLA · language-conditioned policy", { exact: true })
    .waitFor();
  checks.push("Explicit VLA links still select their saved GPU workflow");
  const jobs = await (
    await page.request.get(base + "/api/workbench/jobs")
  ).json();
  assert.deepEqual(jobs.map((j) => j.id).sort(), previousJobs);
  checks.push(
    "Browsing and restoring workflows starts no simulation or installation jobs",
  );
  assert.deepEqual(errors, []);
  passed = true;
  console.log(JSON.stringify({ status: "passed", checks }, null, 2));
} finally {
  await mkdir(dirname(output), { recursive: true });
  await writeFile(
    output,
    JSON.stringify(
      {
        status: passed ? "passed" : "incomplete",
        checks,
        page_errors: errors,
      },
      null,
      2,
    ) + "\n",
  );
  await browser.close();
}
