// Inspect previously qualified training/recordings; never submits learning or simulation.
import assert from "node:assert/strict";
import { readFile, writeFile } from "node:fs/promises";
import { chromium } from "playwright";
const server = JSON.parse(
  await readFile(process.env.ROBOGOGOGO_TEST_SERVER_FILE, "utf8"),
);
const base = `http://127.0.0.1:${server.port}`;
const run = process.env.ROBOGOGOGO_TEST_PHYSICS_RUN_ID;
const job = process.env.ROBOGOGOGO_TEST_PHYSICS_JOB_ID;
assert(run && job);
const browser = await chromium.launch({
  headless: true,
  executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE,
  args: ["--no-sandbox", "--disable-dev-shm-usage"],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 1050 } });
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
const api = async (path) => {
  const r = await page.request.get(base + "/api/workbench" + path);
  assert(r.ok());
  return r.json();
};
const initial = {
  jobs: (await api("/jobs")).map((j) => j.id).sort(),
  learning: (await api("/online-training")).map((r) => r.id).sort(),
};
try {
  await page.goto(base + "/runs/");
  await page.locator(`a[href="/train/?run=${run}"]`).click();
  await page.getByTestId("online-training-run").waitFor();
  assert.equal(await page.getByTestId("online-training-run").count(), 1);
  assert.equal(
    await page.getByLabel("Interaction budget", { exact: true }).count(),
    0,
  );
  await page
    .getByRole("button", { name: "Resume with twice the budget", exact: true })
    .waitFor({ state: "visible" });
  await page
    .getByRole("link", { name: "Show all training runs", exact: true })
    .waitFor();
  await page.goto(base + "/simulate/?job=" + job);
  await page
    .getByText("Physical feedback", { exact: true })
    .waitFor({ timeout: 60000 });
  await page
    .getByRole("button", { name: "Play recording", exact: true })
    .click();
  await page.waitForFunction(
    () =>
      Number(
        document
          .querySelector('[data-testid="recording-frame-position"]')
          ?.textContent?.split("/")[0] ?? 0,
      ) > 0,
  );
  assert.equal(await page.locator(".react-flow").count(), 0);
  const final = {
    jobs: (await api("/jobs")).map((j) => j.id).sort(),
    learning: (await api("/online-training")).map((r) => r.id).sort(),
  };
  assert.deepEqual(final, initial);
  assert.deepEqual(errors, []);
  await writeFile(
    process.env.ROBOGOGOGO_TEST_OUTPUT,
    JSON.stringify(
      {
        status: "passed",
        training_run: run,
        recorded_job: job,
        training_resume_controls: "visible",
        saved_physics_playback: "passed",
        job_ids_preserved: final.jobs.length,
        learning_ids_preserved: final.learning.length,
        page_errors: errors,
      },
      null,
      2,
    ) + "\n",
  );
  console.log(
    "Existing training, resume controls and recorded physics playback passed; history unchanged",
  );
} finally {
  await browser.close();
}
