// Explicitly run one existing stopped checkpoint in an isolated qualification workspace.
import assert from "node:assert/strict";
import { readFile, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { chromium } from "playwright";
const meta = JSON.parse(
  await readFile(process.env.ROBOGOGOGO_TEST_SERVER_FILE, "utf8"),
);
const base = `http://127.0.0.1:${meta.port}`,
  id = process.env.ROBOGOGOGO_TEST_CHECKPOINT_RUN,
  output = process.env.ROBOGOGOGO_TEST_OUTPUT;
assert(id, "Choose an existing stopped checkpoint explicitly");
const browser = await chromium.launch({
  headless: true,
  executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE,
  args: ["--no-sandbox", "--disable-dev-shm-usage"],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 1050 } }),
  errors = [];
page.on("pageerror", (e) => errors.push(e.message));
async function api(path) {
  const response = await page.request.get(base + "/api/workbench" + path);
  assert(response.ok(), await response.text());
  return response.json();
}
const run = await api(`/online-training/${id}`);
assert.equal(run.status, "cancelled");
assert(run.checkpoint_steps > 0);
assert.equal(run.final_evaluation, null);
const work = meta.workspace + `/learning/${id}/work`,
  latest = JSON.parse(await readFile(work + "/latest.json", "utf8"));
const hash = async (path) =>
  createHash("sha256")
    .update(await readFile(path))
    .digest("hex");
const weights = work + "/" + latest.checkpoint + "/model.safetensors",
  beforeHash = await hash(weights);
const evidence = {
  status: "failed",
  checks: [],
  checkpoint_steps: run.checkpoint_steps,
  weight_sha256: beforeHash,
};
try {
  await page.goto(base + `/train/?run=${id}`);
  const button = page.getByRole("button", {
    name: "Run checkpoint in simulation",
    exact: true,
  });
  await button.waitFor();
  assert(await button.isEnabled());
  await page
    .getByRole("region", { name: "Test saved checkpoint", exact: true })
    .waitFor();
  await page.screenshot({ path: output + ".shortcut.png", fullPage: true });
  await button.click();
  await page.waitForURL(/\/simulate\/\?job=/, { timeout: 90000 });
  const identity = new URL(page.url()).searchParams.get("job");
  evidence.job = identity;
  let job;
  const end = Date.now() + 600000;
  while (Date.now() < end) {
    job = await api(`/jobs/${identity}`);
    if (!["queued", "running", "cancelling"].includes(job.status)) break;
    const progress = Object.values(job.nodes).find(
      (n) => n.status === "running",
    );
    console.log(progress?.message ?? job.status);
    await new Promise((resolve) => setTimeout(resolve, 10000));
  }
  evidence.job_status = job.status;
  evidence.job_error = job.error;
  await writeFile(output, JSON.stringify(evidence, null, 2) + "\n");
  assert.equal(job.status, "succeeded", job.error);
  const task = job.graph.nodes.find((n) => n.type === "task"),
    policy = job.graph.nodes.find((n) => n.type === "policy");
  assert.deepEqual(
    task.parameters.config.robots,
    run.request.environment.robots,
  );
  assert.equal(task.parameters.config.task, run.request.environment.task);
  assert.equal(policy.parameters.kind, "process");
  assert.deepEqual(policy.parameters.command.slice(-2), [
    "--checkpoint-sha256",
    latest.sha256,
  ]);
  const recordings = await api(`/jobs/${identity}/recordings`);
  assert(recordings.length > 0);
  assert(recordings[0].steps > 0);
  evidence.recording = {
    steps: recordings[0].steps,
    success: recordings[0].success,
  };
  const play = page.getByRole("button", {
    name: "Play recording",
    exact: true,
  });
  await play.waitFor({ timeout: 30000 });
  await play.click();
  await page.screenshot({ path: output + ".simulation.png", fullPage: true });
  const after = await api(`/online-training/${id}`);
  assert.equal(after.status, run.status);
  assert.equal(after.checkpoint_steps, run.checkpoint_steps);
  assert.equal(await hash(weights), beforeHash);
  assert.deepEqual(errors, []);
  evidence.status = "passed";
  evidence.page_errors = errors;
  evidence.checks.push(
    "Stopped checkpoint action starts the exact data-only actor with the saved robot/environment",
    "A fresh native trial and recording are produced without changing training state or checkpoint bytes",
  );
} finally {
  evidence.page_errors = errors;
  await writeFile(output, JSON.stringify(evidence, null, 2) + "\n");
  await browser.close();
}
console.log(
  "Stopped checkpoint -> matching native simulation -> recording passed",
);
