// Read-only UX, copied links and validation; no experiments are submitted.
import assert from "node:assert/strict";
import { readFile, writeFile } from "node:fs/promises";
import { chromium } from "playwright";
const metadata = JSON.parse(
  await readFile(process.env.ROBOGOGOGO_TEST_SERVER_FILE, "utf8"),
);
const base = `http://127.0.0.1:${metadata.port}`,
  output = process.env.ROBOGOGOGO_TEST_OUTPUT;
const browser = await chromium.launch({
  headless: true,
  executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE,
  args: ["--no-sandbox", "--disable-dev-shm-usage"],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 1050 } });
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
async function api(path) {
  const r = await page.request.get(base + "/api/workbench" + path);
  assert(r.ok());
  return r.json();
}
const before = {
  jobs: (await api("/jobs")).map((j) => j.id).sort(),
  learning: (await api("/online-training")).map((r) => r.id).sort(),
};
const evidence = { status: "failed", checks: [] };
try {
  await page.goto(base + "/train/");
  await page.getByLabel("Online training task", { exact: true }).waitFor();
  assert.equal(
    await page.getByLabel("Online training task", { exact: true }).inputValue(),
    "",
  );
  assert(
    await page
      .getByRole("button", { name: "Continue to training plan", exact: true })
      .isDisabled(),
  );
  await page
    .getByLabel("Online training task", { exact: true })
    .selectOption("kinova-groceries");
  await page
    .getByRole("button", { name: "Continue to training plan", exact: true })
    .click();
  await page
    .getByRole("heading", { name: "2. How much practice?", exact: true })
    .waitFor();
  assert(
    !(await page.getByLabel("Learning algorithm", { exact: true }).isVisible()),
  );
  await page.screenshot({ path: output + ".plan.png", fullPage: true });
  await page
    .getByRole("button", { name: "Review experiment", exact: true })
    .click();
  await page.reload();
  await page
    .getByRole("heading", { name: "3. Review your experiment", exact: true })
    .waitFor();
  await page.goBack();
  await page
    .getByRole("heading", { name: "2. How much practice?", exact: true })
    .waitFor();
  await page.goForward();
  await page
    .getByRole("heading", { name: "3. Review your experiment", exact: true })
    .waitFor();
  evidence.checks.push(
    "New experiments require a task; copied review links and Back/Forward preserve the plan",
  );
  await page.goto(
    base + "/train/?train=kinova-groceries&step=plan&plan=custom&steps=10",
  );
  await page
    .getByRole("button", { name: "Review experiment", exact: true })
    .click();
  await page
    .getByRole("alert")
    .getByText(/Allow more than/)
    .waitFor();
  assert.equal(new URL(page.url()).searchParams.get("step"), "plan");
  const catalog = await api("/catalog");
  const goal = catalog.presets.find(
    (p) =>
      p.config.backend === "gym-robotics" && !p.config.kwargs?.policy_profile,
  );
  assert(goal);
  await page.goto(base + `/train/?train=${goal.id}&step=plan&algorithm=tdmpc2`);
  await page
    .getByRole("button", { name: "Review experiment", exact: true })
    .click();
  await page
    .getByRole("alert")
    .getByText(/TD-MPC2 needs a robosuite task/)
    .waitFor();
  await page.getByRole("button", { name: /Choose a task/ }).click();
  assert.equal(
    await page.getByLabel("Online training task", { exact: true }).inputValue(),
    goal.id,
  );
  evidence.checks.push(
    "Invalid budgets and incompatible methods are explained without changing the robot or starting work",
  );
  await page.goto(
    base + "/models/?train=kinova-groceries&algorithm=tdmpc2#online-training",
  );
  await page.waitForURL(/\/train\//);
  await page
    .getByRole("button", { name: "Continue to training plan", exact: true })
    .click();
  await page.getByText("Advanced settings", { exact: true }).click();
  assert.equal(
    await page.getByLabel("Learning algorithm", { exact: true }).inputValue(),
    "tdmpc2",
  );
  assert.equal(
    await page.getByLabel("Simulation workers", { exact: true }).inputValue(),
    "1",
  );
  await page.goto(base + "/train/?run=missing-experiment");
  await page.getByRole("alert").waitFor();
  await page.getByRole("link", { name: "Back to Runs", exact: true }).waitFor();
  evidence.checks.push(
    "Legacy model links open the guided setup and missing experiment links provide recovery",
  );
  const runId = process.env.ROBOGOGOGO_TEST_RUN_ID;
  if (runId) {
    await page.goto(base + "/train/?run=" + runId);
    await page
      .getByRole("heading", {
        name: "What did the policy achieve?",
        exact: true,
      })
      .waitFor();
    assert.equal(
      await page.getByLabel("Online training task", { exact: true }).count(),
      0,
    );
    await page
      .getByRole("button", { name: "Continue from checkpoint", exact: true })
      .waitFor();
    await page.screenshot({ path: output + ".result.png", fullPage: true });
  }
  await page.setViewportSize({ width: 390, height: 844 });
  for (const path of [
    "/train/",
    "/train/?train=kinova-groceries&step=plan",
    "/train/?train=kinova-groceries&step=review",
  ]) {
    await page.goto(base + path);
    await page
      .getByRole("heading", {
        name: "What should your robot practise?",
        exact: true,
      })
      .waitFor();
    assert(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
      path,
    );
  }
  await page.screenshot({ path: output + ".mobile.png", fullPage: true });
  const after = {
    jobs: (await api("/jobs")).map((j) => j.id).sort(),
    learning: (await api("/online-training")).map((r) => r.id).sort(),
  };
  assert.deepEqual(after, before);
  assert.deepEqual(errors, []);
  evidence.checks.push(
    "Mobile setup has no horizontal overflow and all saved experiment IDs remain unchanged",
  );
  evidence.status = "passed";
} finally {
  evidence.page_errors = errors;
  await writeFile(output, JSON.stringify(evidence, null, 2) + "\n");
  await browser.close();
}
console.log(
  "Guided training navigation, validation, legacy links, recovery and mobile passed",
);
