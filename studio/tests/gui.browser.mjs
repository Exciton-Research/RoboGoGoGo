import assert from "node:assert/strict";
import { chromium } from "playwright";

const base = process.env.ROBOGOGOGO_GUI_BASE_URL ?? "http://127.0.0.1:8765";
const browser = await chromium.launch({
  headless: true,
  ...(process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE
    ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE }
    : {}),
  args: ["--no-sandbox"],
});
const errors = [],
  checks = [];
const catalog = await fetch(base + "/api/workbench/catalog").then((r) =>
  r.json(),
);
const graph = catalog.templates.find((t) => t.id === "policy").graph;
const job = (id, name, created_at = 100, workflow = graph) => ({
  id: id.repeat(32),
  name,
  graph: workflow,
  status: "succeeded",
  error: null,
  created_at,
  nodes: {},
});
const page = async () => {
  const p = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
  p.on("pageerror", (e) => errors.push(e.message));
  return p;
};
const gate = () => {
  let release;
  const promise = new Promise((resolve) => (release = resolve));
  return { promise, release };
};
const expectEventually = async (fn) => {
  for (let i = 0; i < 100; i++) {
    if (await fn()) return;
    await new Promise((r) => setTimeout(r, 30));
  }
  assert(await fn());
};
try {
  let p = await page(),
    wait = gate();
  await p.route("**/api/workbench/jobs", async (route) => {
    await wait.promise;
    await route.fulfill({ json: [] });
  });
  await p.goto(base + "/compare/");
  await p.getByText("Loading simulation runs…", { exact: true }).waitFor();
  assert.equal(
    await p
      .getByText("No fresh simulation runs yet.", { exact: false })
      .count(),
    0,
  );
  wait.release();
  await p
    .getByText("No fresh simulation runs yet.", { exact: false })
    .waitFor();
  checks.push("comparison_loading_is_distinct_from_empty");
  await p.close();
  p = await page();
  let unavailable = true;
  await p.route("**/api/workbench/jobs", (route) =>
    route.fulfill(
      unavailable
        ? { status: 503, json: { detail: "Audit fixture: unavailable" } }
        : { json: [] },
    ),
  );
  await p.goto(base + "/compare/");
  await p.getByRole("main").getByRole("alert").waitFor();
  assert.equal(
    await p
      .getByText("No fresh simulation runs yet.", { exact: false })
      .count(),
    0,
  );
  unavailable = false;
  await p
    .getByRole("button", { name: "Retry loading runs", exact: true })
    .click();
  await p
    .getByText("No fresh simulation runs yet.", { exact: false })
    .waitFor();
  checks.push("comparison_error_retry");
  await p.close();
  p = await page();
  unavailable = true;
  const unverified = structuredClone(catalog);
  unverified.models[0].status = "experimental";
  unverified.models[0].validation = "Awaiting local validation.";
  await p.route("**/api/workbench/catalog", (route) =>
    route.fulfill(
      unavailable
        ? {
            status: 503,
            json: { detail: "Audit fixture: catalog unavailable" },
          }
        : { json: unverified },
    ),
  );
  await p.goto(base + "/models/");
  await p
    .getByRole("button", { name: "Retry loading models", exact: true })
    .waitFor();
  unavailable = false;
  await p
    .getByRole("button", { name: "Retry loading models", exact: true })
    .click();
  await p
    .getByText("OpenVLA · policy · Not locally verified", { exact: true })
    .waitFor();
  checks.push("model_retry_and_honest_verification_badge");
  await p.close();
  p = await page();
  let connection = {
    id: "openai",
    name: "OpenAI",
    configured: true,
    model: "fixture-model",
    environment: "OPENAI_API_KEY",
    source: "local workspace",
  };
  await p.route("**/api/workbench/connections", (route) =>
    route.fulfill({ json: [connection] }),
  );
  await p.route("**/api/workbench/connections/openai", (route) => {
    if (route.request().method() === "DELETE") {
      connection = {
        ...connection,
        configured: false,
        model: "",
        source: "not configured",
      };
      return route.fulfill({ json: [connection] });
    }
    return route.fulfill({
      status: 503,
      json: { detail: "Audit fixture: save unavailable" },
    });
  });
  await p.goto(base + "/settings/");
  const form = p.locator("form");
  await form.getByLabel("Default model ID").waitFor();
  await form
    .getByRole("button", { name: "Remove local connection", exact: true })
    .click();
  await form.getByText("Local connection removed.", { exact: false }).waitFor();
  assert.equal(await form.getByLabel("Default model ID").inputValue(), "");
  await form
    .getByRole("button", { name: "Save connection", exact: true })
    .click();
  await form.getByRole("alert").waitFor();
  assert.equal(
    await form.getByText("Local connection removed.", { exact: false }).count(),
    0,
  );
  checks.push("connection_removal_and_error_feedback");
  await p.close();
  p = await page();
  const jobs = [
    job("a", "AUDIT run A"),
    job("b", "AUDIT run B"),
    job("c", "AUDIT run C"),
  ];
  await p.route("**/api/workbench/jobs", (route) =>
    route.fulfill({ json: jobs }),
  );
  await p.route("**/api/workbench/comparisons", (route) =>
    route.fulfill({
      json: {
        url: "/report",
        result: {
          matched_conditions: true,
          notes: [],
          runs: [
            {
              label: "Fixture",
              trials: 1,
              errors: 0,
              native_success_rate: 1,
              mean_steps: 20,
              mean_inference_seconds: null,
            },
          ],
        },
      },
    }),
  );
  await p.goto(base + "/compare/");
  for (const name of ["AUDIT run A", "AUDIT run B"])
    await p
      .locator("label")
      .filter({ hasText: name })
      .getByRole("checkbox")
      .check();
  await p.getByRole("button", { name: "Compare 2 runs", exact: true }).click();
  await p
    .getByRole("heading", {
      name: "Matched experimental conditions",
      exact: true,
    })
    .waitFor();
  await p
    .locator("label")
    .filter({ hasText: "AUDIT run C" })
    .getByRole("checkbox")
    .check();
  assert.equal(
    await p
      .getByRole("heading", {
        name: "Matched experimental conditions",
        exact: true,
      })
      .count(),
    0,
  );
  checks.push("comparison_selection_invalidates_old_report");
  await p.close();
  p = await page();
  const old = job("a", "AUDIT saved motion run"),
    preview = job("c", "Preview robot environment", 200),
    queried = [];
  await p.route("**/api/workbench/jobs", (route) =>
    route.fulfill({ json: [old] }),
  );
  await p.route("**/api/workbench/preview", (route) =>
    route.fulfill({ json: preview, status: 202 }),
  );
  await p.route("**/api/workbench/jobs/*/scene", (route) => {
    queried.push(route.request().url().split("/").at(-2));
    return route.fulfill({
      json: { available: false, job_status: "succeeded" },
    });
  });
  await p.route("**/api/workbench/jobs/*/recordings", (route) =>
    route.fulfill({ json: [] }),
  );
  await p.route("**/api/workbench/jobs/*/log", (route) =>
    route.fulfill({ json: { text: "" } }),
  );
  await p.goto(base + "/workbench/?template=policy");
  await p.getByRole("button", { name: "Reset & preview", exact: true }).click();
  await expectEventually(() => queried.includes(preview.id));
  await p.getByRole("tab", { name: "Runs", exact: true }).click();
  await p.getByRole("button", { name: /AUDIT saved motion run/ }).click();
  await expectEventually(() => queried.at(-1) === old.id);
  checks.push("selected_run_overrides_newer_preview");
  await p.close();
  p = await page();
  const recorded = catalog.templates.find((t) => t.id === "vla-demo").graph,
    a = job("a", "AUDIT recording A", 100, recorded),
    b = job("b", "AUDIT recording B", 200, recorded);
  const cfg = catalog.presets.find((p) => p.id === "openvla-libero").config;
  const image =
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/l9sAAAAASUVORK5CYII=";
  const packet = (seed, step, phase = "playback") => ({
    available: true,
    job_status: "succeeded",
    observation: {
      phase,
      backend: cfg.backend,
      task: cfg.task,
      robots: cfg.robots,
      instruction: cfg.instruction,
      seed,
      step,
      max_steps: 20,
      simulation_time: step / 20,
      updated_at: Date.now() / 1000,
      images: { agentview: image },
      state: [],
      state_names: [],
      action: null,
      reward: 0,
      success: false,
      policy: null,
    },
  });
  const recordings = (id) =>
    id === a.id
      ? [
          { path: "a0.zip", seed: 0 },
          { path: "a1.zip", seed: 1 },
        ]
      : [{ path: "b0.zip", seed: 3 }];
  let late = gate(),
    requested = gate();
  await p.route("**/api/workbench/jobs", (route) =>
    route.fulfill({ json: [a, b] }),
  );
  await p.route("**/api/workbench/jobs/*/log", (route) =>
    route.fulfill({ json: { text: "" } }),
  );
  await p.route("**/api/workbench/jobs/*/scene", (route) =>
    route.fulfill({
      json: route.request().url().includes(a.id)
        ? packet(1, 20, "complete")
        : packet(3, 11, "complete"),
    }),
  );
  await p.route("**/api/workbench/jobs/*/recordings", (route) =>
    route.fulfill({
      json: recordings(route.request().url().split("/").at(-2)).map((r) => ({
        ...r,
        steps: 20,
        hz: 20,
        task: cfg.task,
        success: false,
      })),
    }),
  );
  await p.route("**/api/workbench/jobs/*/frame?*", async (route) => {
    const u = new URL(route.request().url()),
      path = u.searchParams.get("path"),
      index = Number(u.searchParams.get("index"));
    if (path === "a0.zip" && index === 7) {
      requested.release();
      await late.promise;
    }
    await route.fulfill({
      json: packet(path === "a1.zip" ? 1 : path === "a0.zip" ? 0 : 3, index),
    });
  });
  await p.goto(base + "/workbench/?template=vla-demo");
  await p.getByRole("tab", { name: "Runs", exact: true }).click();
  await p.getByRole("button", { name: /AUDIT recording A/ }).click();
  const range = p.getByLabel("Robot recording frame", { exact: true }),
    camera = p.getByTestId("robot-camera-frame");
  await p.getByLabel("Recorded episode", { exact: true }).waitFor();
  await expectEventually(
    async () =>
      (await p.getByLabel("Recorded episode", { exact: true }).inputValue()) ===
        "a1.zip" && (await range.inputValue()) === "20",
  );
  await p
    .getByLabel("Recorded episode", { exact: true })
    .selectOption("a0.zip");
  await expectEventually(
    async () => (await camera.getAttribute("data-step")) === "0",
  );
  checks.push("recording_seed_and_slider_match_visible_frame");
  await range.fill("7");
  await requested.promise;
  await p.getByRole("tab", { name: "Runs", exact: true }).click();
  await p.getByRole("button", { name: /AUDIT recording B/ }).click();
  await expectEventually(
    async () => (await camera.getAttribute("data-step")) === "11",
  );
  late.release();
  await p.waitForTimeout(150);
  assert.equal(await camera.getAttribute("data-step"), "11");
  assert.equal(await range.inputValue(), "11");
  checks.push("late_replay_frame_cannot_replace_another_run");
  await p.close();
  p = await page();
  await p.goto(base + "/workbench/?template=policy");
  await p
    .getByLabel("Configure node", { exact: true })
    .selectOption("simulate");
  assert.equal(
    await p.getByLabel("Steps per episode", { exact: true }).inputValue(),
    "400",
  );
  await p.getByRole("tab", { name: "Nodes", exact: true }).click();
  await p.getByRole("button", { name: "Run simulation", exact: true }).click();
  assert.equal(
    await p.getByLabel("Steps per episode", { exact: true }).inputValue(),
    "400",
  );
  checks.push("new_simulation_nodes_default_to_400");
  await p.close();
  p = await page();
  await p.goto(base + "/workbench/?template=policy");
  await p.getByLabel("Configure node", { exact: true }).selectOption("task");
  const panda = catalog.presets.find(
    (preset) => preset.id === "panda-tabletop",
  ).config;
  const importEnvironment = async (value) => {
    const response = p.waitForResponse("**/api/workbench/environment-config");
    await p.getByLabel("Environment JSON file", { exact: true }).setInputFiles({
      name: "environment.json",
      mimeType: "application/json",
      buffer: Buffer.from(JSON.stringify(value)),
    });
    return (await response).status();
  };
  const exportGraph = async () => {
    const pending = p.waitForEvent("download");
    await p.getByTitle("Export workflow JSON", { exact: true }).click();
    const fs = await import("node:fs/promises");
    return JSON.parse(await fs.readFile(await (await pending).path(), "utf8"));
  };
  assert.equal(await importEnvironment(panda), 200);
  await expectEventually(
    async () =>
      (await p.getByLabel("Task preset", { exact: true }).inputValue()) ===
      "custom",
  );
  assert.equal(
    (await exportGraph()).nodes.find((n) => n.type === "goal").parameters.text,
    panda.instruction,
  );
  await p.getByLabel("Configure node", { exact: true }).selectOption("goal");
  await p.getByLabel("Your goal", { exact: true }).fill("Inspect the cube.");
  await p.getByLabel("Configure node", { exact: true }).selectOption("task");
  assert.equal(await importEnvironment({ config: panda }), 200);
  assert.equal(
    (await exportGraph()).nodes.find((n) => n.type === "goal").parameters.text,
    "Inspect the cube.",
  );
  assert.equal(await importEnvironment({}), 422);
  await p
    .getByRole("alert")
    .filter({ hasText: /backend|required|task|instruction/i })
    .first()
    .waitFor();
  assert.equal(
    (await exportGraph()).nodes.find((n) => n.type === "task").parameters.config
      .task,
    panda.task,
  );
  checks.push(
    "environment_import_updates_example_preserves_custom_goal_and_rejects_invalid_config",
  );
  await p.close();
  p = await page();
  let suite = null,
    submitted = null,
    resumes = 0;
  const suiteId = "e".repeat(32),
    caseId = "f".repeat(32);
  await p.route("**/api/workbench/jobs", (route) =>
    route.fulfill({ json: [] }),
  );
  await p.route("**/api/workbench/evaluations", (route) => {
    if (route.request().method() === "POST") {
      submitted = route.request().postDataJSON();
      suite = {
        id: suiteId,
        name: "UI coverage fixture",
        status: "running",
        completed_cases: 0,
        expected_trials: 4,
        specification: submitted,
        results: [],
        cells: [],
      };
      return route.fulfill({ json: suite });
    }
    return route.fulfill({ json: suite ? [suite] : [] });
  });
  await p.route(`**/api/workbench/evaluations/${suiteId}/resume`, (route) => {
    resumes++;
    suite.status = "running";
    return route.fulfill({ json: suite });
  });
  await p.goto(base + "/compare/");
  const panel = p.getByRole("region", {
    name: "Evaluation suites",
    exact: true,
  });
  await panel.getByText("Configure evaluation", { exact: true }).click();
  await panel
    .getByLabel("Evaluation environments", { exact: true })
    .selectOption(["libero-spatial"]);
  await panel
    .getByRole("checkbox", { name: "π0.5 · LIBERO", exact: true })
    .check();
  await panel
    .getByRole("button", { name: "Validate evaluation", exact: true })
    .click();
  await panel.getByText(/Ready: 2 policy.*4 scheduled trials/).waitFor();
  await panel
    .getByRole("button", { name: "Run evaluation", exact: true })
    .click();
  await panel
    .getByRole("button", { name: "Cancel evaluation", exact: true })
    .waitFor();
  assert.deepEqual(submitted.seeds, [0, 1]);
  assert.equal(submitted.steps, 400);
  suite = {
    ...suite,
    status: "completed",
    completed_cases: 2,
    results: [
      {
        policy: "smolvla-libero",
        expected_trials: 2,
        known_outcomes: 2,
        native_successes: 1,
        native_success_rate: 0.5,
        errors: 0,
        workflow_errors: 0,
      },
      {
        policy: "pi05-libero",
        expected_trials: 2,
        known_outcomes: 0,
        native_successes: 0,
        native_success_rate: null,
        errors: 2,
        workflow_errors: 1,
      },
    ],
    cells: [
      {
        policy: "smolvla-libero",
        environment: "spatial-0",
        status: "succeeded",
        job: caseId,
        trials: [
          { seed: 0, steps: 86, success: true },
          { seed: 1, steps: 400, success: false },
        ],
      },
      {
        policy: "pi05-libero",
        environment: "spatial-0",
        status: "failed",
        error: "CUDA out of memory",
        diagnostic: {
          category: "gpu_memory",
          hint: "GPU memory was exhausted.",
        },
        trials: [
          { seed: 0, steps: 0, success: null, error: "CUDA out of memory" },
          { seed: 1, steps: 0, success: null, error: "CUDA out of memory" },
        ],
      },
    ],
  };
  await panel
    .getByRole("button", { name: "Refresh evaluations", exact: true })
    .click();
  await panel
    .getByRole("region", { name: "Evaluation coverage results", exact: true })
    .getByText("Unknown", { exact: true })
    .waitFor();
  await panel
    .locator("summary")
    .filter({ hasText: "smolvla-libero · spatial-0" })
    .click();
  await panel.getByText("Not reached", { exact: true }).waitFor();
  await panel
    .locator("summary")
    .filter({ hasText: "pi05-libero · spatial-0" })
    .click();
  await panel.getByText("GPU memory was exhausted.", { exact: true }).waitFor();
  checks.push(
    "evaluation_preserves_scheduled_coverage_and_separates_native_failure_from_execution_error",
  );
  suite.status = "interrupted";
  await panel
    .getByRole("button", { name: "Refresh evaluations", exact: true })
    .click();
  await panel
    .getByRole("button", { name: "Resume unfinished cases", exact: true })
    .click();
  await expectEventually(async () => resumes === 1);
  checks.push("interrupted_evaluation_can_resume_from_the_gui");
  await p.close();
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ checks, page_errors: errors }, null, 2));
} finally {
  await browser.close();
}
