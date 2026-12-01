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
    requested = gate(),
    playingFrame = gate(),
    playingRequested = gate();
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
    if (path === "a0.zip" && index === 1) {
      playingRequested.release();
      await playingFrame.promise;
    }
    await route.fulfill({
      json: packet(path === "a1.zip" ? 1 : path === "a0.zip" ? 0 : 3, index),
    });
  });
  await p.route("**/api/workbench/jobs/*/diagnostics?*", (route) =>
    route.fulfill({
      json: {
        evaluation_scope: { label: "Native task evidence" },
        findings: [
          {
            category: "robot_motion_measured",
            message: "Measured robot position changed.",
            frame: 2,
          },
        ],
        limit: "Measurements do not prove task competence.",
      },
    }),
  );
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
  await p.getByRole("button", { name: "Play recording", exact: true }).click();
  await playingRequested.promise;
  assert.equal(
    await p.getByTestId("recording-frame-position").innerText(),
    "0/20",
  );
  assert.equal(await p.getByText("Loading frame…", { exact: true }).count(), 0);
  await p.getByText("Buffering…", { exact: true }).waitFor();
  assert.equal(
    await p.getByTestId("recording-frame-position").innerText(),
    "0/20",
  );
  await p.getByRole("button", { name: "Pause recording", exact: true }).click();
  playingFrame.release();
  await expectEventually(
    async () => (await camera.getAttribute("data-step")) === "1",
  );
  checks.push("playback_buffers_without_replacing_the_frame_counter");
  await p
    .locator("summary")
    .filter({ hasText: "Run evidence and diagnostics" })
    .click();
  await p.getByRole("button", { name: "Show frame 2", exact: true }).click();
  await expectEventually(
    async () =>
      (await camera.getAttribute("data-step")) === "2" &&
      (await range.inputValue()) === "2",
  );
  checks.push("diagnostic_evidence_jumps_to_the_exact_recorded_frame");
  await range.fill("7");
  await requested.promise;
  assert.equal(
    await p.getByTestId("recording-frame-position").innerText(),
    "2/20",
  );
  await p.getByText("Loading frame…", { exact: true }).waitFor();
  assert.equal(
    await p.getByTestId("recording-frame-position").innerText(),
    "2/20",
  );
  checks.push("slow_seek_preserves_visible_frame_counter");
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
  const plateGoal = "pick up the plate and put it on the table";
  const customGraph = structuredClone(
    catalog.templates.find((t) => t.id === "pi05-libero").graph,
  );
  customGraph.nodes.find((n) => n.type === "goal").parameters.text = plateGoal;
  const customJob = job(
    "d",
    "AUDIT custom plate instruction",
    300,
    customGraph,
  );
  const customPacket = packet(0, 400, "complete");
  customPacket.observation.success = true;
  customPacket.observation.max_steps = 400;
  customPacket.observation.task_metadata = {
    terminate_on_native_success: false,
  };
  customPacket.observation.policy = {
    effective_instruction: plateGoal,
    language_input: { instruction: plateGoal, token_count: 44 },
  };
  customPacket.observation.evaluation_scope = {
    purpose: "policy",
    instruction_matches_native_task: false,
    label: "Custom goal is not independently evaluated",
  };
  await p.route("**/api/workbench/jobs", (route) =>
    route.fulfill({ json: [customJob] }),
  );
  await p.route("**/api/workbench/jobs/*/scene", (route) =>
    route.fulfill({ json: customPacket }),
  );
  await p.route("**/api/workbench/jobs/*/recordings", (route) =>
    route.fulfill({ json: [] }),
  );
  await p.route("**/api/workbench/jobs/*/log", (route) =>
    route.fulfill({ json: { text: "" } }),
  );
  await p.goto(base + "/workbench/?template=pi05-libero");
  await p.getByRole("tab", { name: "Runs", exact: true }).click();
  await p
    .getByRole("button", { name: /AUDIT custom plate instruction/ })
    .click();
  await p
    .getByLabel("Verified model input", { exact: true })
    .getByText(plateGoal, { exact: true })
    .waitFor();
  const scopePanel = p.getByLabel("Evaluation scope", { exact: true });
  await scopePanel.getByText(/Goal outcome is unverified/).waitFor();
  assert.equal(await p.getByText("Goal reached", { exact: true }).count(), 0);
  const benchmarkFeedback = scopePanel.locator("details");
  assert.equal(await benchmarkFeedback.getAttribute("open"), null);
  await benchmarkFeedback.locator("summary").click();
  await benchmarkFeedback.getByText(cfg.instruction, { exact: true }).waitFor();
  await benchmarkFeedback
    .getByText(/does not stop your custom-goal run/)
    .waitFor();
  checks.push(
    "custom_goal_shows_tokenized_model_input_without_unrelated_success_claim",
  );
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
  await p
    .getByRole("region", { name: "Run purpose", exact: true })
    .getByText(/No task-solving policy is connected/)
    .waitFor();
  await p
    .getByRole("button", { name: "Run motion check", exact: true })
    .waitFor();
  await p.getByLabel("Configure node", { exact: true }).selectOption("task");
  await p
    .getByLabel("Task preset", { exact: true })
    .selectOption("sawyer-tool-hang");
  await p
    .getByRole("button", { name: "Choose compatible template", exact: true })
    .click();
  const choices = p.getByRole("dialog", {
    name: "Compatible environment templates",
    exact: true,
  });
  await choices
    .getByText(
      /No verified learned-policy recipe is registered for this robot and task/,
    )
    .waitFor();
  await choices
    .getByRole("button", {
      name: "Switch to Panda trained example",
      exact: true,
    })
    .click();
  await p
    .getByRole("region", { name: "Policy evaluation budget", exact: true })
    .waitFor();
  await p.getByRole("button", { name: "Run workflow", exact: true }).waitFor();
  await p
    .getByLabel("Selected robot control", { exact: true })
    .getByText(/full simulator state/i)
    .waitFor();
  assert.equal(
    await p.getByRole("region", { name: "Run purpose", exact: true }).count(),
    0,
  );
  await p
    .getByLabel("Configure node", { exact: true })
    .selectOption("simulate");
  assert.equal(
    await p.getByLabel("Steps per episode", { exact: true }).inputValue(),
    "400",
  );
  await p.getByRole("button", { name: "Use 700 steps", exact: true }).click();
  assert.equal(
    await p.getByLabel("Steps per episode", { exact: true }).inputValue(),
    "700",
  );
  checks.push(
    "motion_check_is_disclosed_before_run_and_trained_toolhang_switch_is_explicit",
  );
  await p.close();
  p = await page();
  await p.goto(base + "/workbench/?template=policy");
  await p.getByRole("button", { name: "Robots & assets", exact: true }).click();
  const library = p.getByRole("dialog", {
    name: "Robot and asset library",
    exact: true,
  });
  await library
    .getByLabel("Library policy support", { exact: true })
    .selectOption("packaged");
  await library
    .getByLabel("Search simulation library", { exact: true })
    .fill("tool");
  await library
    .getByRole("heading", {
      name: "Panda · ToolHang trained policy",
      exact: true,
    })
    .waitFor();
  assert.equal(
    await library
      .getByRole("heading", { name: "Sawyer · Hang a tool", exact: true })
      .count(),
    0,
  );
  await library
    .getByLabel("Library policy support", { exact: true })
    .selectOption("custom");
  await library
    .getByLabel("Search simulation library", { exact: true })
    .fill("tool");
  await library
    .getByRole("heading", { name: "Sawyer · Hang a tool", exact: true })
    .waitFor();
  assert.equal(
    await library
      .getByRole("heading", {
        name: "Panda · ToolHang trained policy",
        exact: true,
      })
      .count(),
    0,
  );
  checks.push(
    "scene_library_distinguishes_packaged_trained_policies_from_bring_your_own",
  );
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
  p = await page();
  await p.route("**/api/workbench/jobs", (route) =>
    route.fulfill({ json: [] }),
  );
  let inspectionCalls = 0,
    importBody = null;
  await p.route("**/api/workbench/policies/inspect", (route) => {
    inspectionCalls++;
    return route.fulfill({
      json: {
        architecture: "smolvla",
        revision: "a".repeat(40),
        normalization: "Saved processors present",
        warning: "Metadata only; task performance unverified",
        input_features: {},
        output_features: {},
        compatible_environments: [
          { id: "libero-spatial", name: "LIBERO Spatial" },
        ],
      },
    });
  });
  await p.route("**/api/workbench/policies/import", (route) => {
    importBody = route.request().postDataJSON();
    return route.fulfill({ json: { id: "b".repeat(32), graph } });
  });
  await p.goto(base + "/models/");
  await p
    .getByLabel("Checkpoint source", { exact: true })
    .selectOption("huggingface");
  await p
    .getByLabel("Adapter profile", { exact: true })
    .selectOption("smolvla-libero");
  await p.getByLabel("Inference device", { exact: true }).selectOption("cuda");
  await p.getByLabel("Checkpoint", { exact: true }).fill("someone/my-policy");
  await p
    .getByRole("button", { name: "Inspect checkpoint", exact: true })
    .click();
  await p
    .getByText("Metadata only; task performance unverified", { exact: true })
    .waitFor();
  await p
    .getByRole("button", { name: "Create policy workflow", exact: true })
    .click();
  await p
    .getByRole("link", { name: "Open imported workflow", exact: true })
    .waitFor();
  assert.equal(importBody.revision, "a".repeat(40));
  await p.getByLabel("Inference device", { exact: true }).selectOption("cpu");
  assert.equal(
    await p
      .getByRole("link", { name: "Open imported workflow", exact: true })
      .count(),
    0,
  );
  assert.equal(
    await p
      .getByRole("button", { name: "Create policy workflow", exact: true })
      .isEnabled(),
    true,
  );
  await p
    .getByRole("button", { name: "Create policy workflow", exact: true })
    .click();
  await p
    .getByRole("link", { name: "Open imported workflow", exact: true })
    .waitFor();
  assert.equal(importBody.device, "cpu");
  await p
    .getByLabel("Environment", { exact: true })
    .selectOption("libero-spatial-1");
  await p
    .getByRole("button", { name: "Create policy workflow", exact: true })
    .click();
  await p
    .getByRole("link", { name: "Open imported workflow", exact: true })
    .waitFor();
  assert.equal(importBody.environment.preset, "libero-spatial-1");
  assert.equal(inspectionCalls, 1);
  checks.push(
    "changing_import_device_or_environment_reuses_metadata_and_requires_a_fresh_workflow",
  );
  let checkFinished = false;
  const checkJob = {
    ...job("9", "Short checkpoint check"),
    status: "running",
    nodes: {
      simulate: {
        status: "running",
        message: "Native policy stepping",
        progress: { step: 7, max_steps: 20 },
        artifacts: [],
      },
    },
  };
  await p.route("**/api/workbench/jobs", (route) =>
    route.request().method() === "POST"
      ? route.fulfill({ json: checkJob, status: 202 })
      : route.fulfill({ json: [] }),
  );
  await p.route(`**/api/workbench/jobs/${checkJob.id}`, (route) =>
    route.fulfill({
      json: checkFinished ? { ...checkJob, status: "succeeded" } : checkJob,
    }),
  );
  await p
    .getByRole("button", { name: "Run 20-step interface check", exact: true })
    .click();
  await p
    .getByText("Native policy stepping · step 7/20", { exact: true })
    .waitFor();
  assert.equal(
    await p
      .getByRole("button", { name: "Interface check running…", exact: true })
      .isDisabled(),
    true,
  );
  checkFinished = true;
  await p.getByText("Interface check completed", { exact: true }).waitFor();
  await p
    .getByText(
      "The policy and simulator executed. This short check does not establish task performance.",
      { exact: true },
    )
    .waitFor();
  checks.push(
    "short_import_check_shows_live_progress_and_prevents_duplicate_submissions",
  );
  await p
    .getByLabel("Checkpoint", { exact: true })
    .fill("someone/other-policy");
  assert.equal(
    await p
      .getByRole("button", { name: "Create policy workflow", exact: true })
      .isDisabled(),
    true,
  );
  assert.equal(
    await p
      .getByRole("link", { name: "Open imported workflow", exact: true })
      .count(),
    0,
  );
  assert.equal(inspectionCalls, 1);
  checks.push(
    "policy_import_pins_inspected_commit_and_invalidates_stale_checkpoint_checks",
  );
  await p.close();

  p = await page();
  const dataJob = job("a", "Curatable run");
  dataJob.nodes = {
    sample: {
      status: "succeeded",
      message: "Recorded",
      artifacts: [{ kind: "episode", path: "sample/run/episode.zip" }],
    },
  };
  const savedSelection = {
    id: "c".repeat(32),
    name: "Keep useful failure",
    created_at: 1,
    contract: { dataset_contract: {} },
    episodes: [
      {
        job: dataJob.id,
        path: "sample/run/episode.zip",
        note: "Keep failed grasp evidence",
        seed: 0,
        steps: 400,
        success: false,
        instruction: "Reach marker",
      },
    ],
  };
  let selections = [],
    curated = null,
    exported = 0;
  await p.route("**/api/workbench/jobs", (route) =>
    route.fulfill({ json: [dataJob] }),
  );
  await p.route(`**/api/workbench/jobs/${dataJob.id}/recordings`, (route) =>
    route.fulfill({
      json: [
        {
          path: "sample/run/episode.zip",
          label: "Episode",
          task: "Reach",
          steps: 400,
          hz: 25,
          seed: 0,
          success: false,
          instruction: "Reach marker",
        },
      ],
    }),
  );
  await p.route("**/api/workbench/selections", (route) => {
    if (route.request().method() === "POST") {
      curated = route.request().postDataJSON();
      selections = [savedSelection];
      return route.fulfill({ json: savedSelection, status: 201 });
    }
    return route.fulfill({ json: selections });
  });
  await p.route(
    `**/api/workbench/selections/${savedSelection.id}/export`,
    (route) => {
      exported++;
      return route.fulfill({
        json: {
          ...job("d", "Export selection"),
          nodes: {
            export: {
              status: "succeeded",
              message: "Exported locally",
              artifacts: [],
            },
          },
        },
        status: 202,
      });
    },
  );
  await p.goto(base + "/datasets/");
  await p.getByRole("checkbox").check();
  await p
    .getByLabel("Quality note for Reach · seed 0", { exact: true })
    .fill("Keep failed grasp evidence");
  await p
    .getByLabel("Selection name", { exact: true })
    .fill("Keep useful failure");
  await p
    .getByRole("button", { name: "Save immutable selection", exact: true })
    .click();
  await p
    .getByRole("heading", { name: "Keep useful failure", exact: true })
    .waitFor();
  assert.equal(curated.episodes[0].note, "Keep failed grasp evidence");
  assert.equal(curated.episodes[0].job, dataJob.id);
  await p
    .getByRole("button", { name: "Export local LeRobot dataset", exact: true })
    .click();
  await p.getByText("Exported locally · succeeded", { exact: true }).waitFor();
  assert.equal(exported, 1);
  assert.equal(
    await p
      .getByRole("link", { name: "Test updated checkpoint", exact: true })
      .getAttribute("href"),
    `/models/?selection=${savedSelection.id}#import-policy`,
  );
  checks.push(
    "curation_keeps_native_failures_quality_notes_and_links_export_to_checkpoint_retest",
  );
  await p.close();

  p = await page();
  const importedGraph = structuredClone(graph);
  importedGraph.name = "Imported checkpoint workflow";
  importedGraph.nodes.find((n) => n.type === "goal").parameters.text =
    "Check the imported goal";
  await p.route("**/api/workbench/jobs", (route) =>
    route.fulfill({ json: [] }),
  );
  await p.route("**/api/workbench/policies/*", (route) =>
    route.fulfill({ json: { id: "b".repeat(32), graph: importedGraph } }),
  );
  await p.goto(base + "/workbench/?policy=" + "b".repeat(32));
  await p
    .getByRole("textbox", { name: "Goal text for goal", exact: true })
    .waitFor();
  assert.equal(
    await p
      .getByRole("textbox", { name: "Goal text for goal", exact: true })
      .inputValue(),
    "Check the imported goal",
  );
  checks.push("imported_policy_deep_link_opens_the_saved_graph_and_goal");
  await p.close();
  p = await page();
  const retestSpec = {
    schema: "robogogogo-evaluation-v1",
    name: "Checkpoint retest review",
    seeds: [0, 1],
    steps: 400,
    environments: [{ id: "task-zero", parameters: { preset: "pendulum" } }],
    policies: [
      { id: "original-policy", graph },
      { id: "updated-checkpoint", graph },
    ],
  };
  await p.route("**/api/workbench/jobs", (route) =>
    route.fulfill({ json: [] }),
  );
  await p.route("**/api/workbench/evaluations", (route) =>
    route.fulfill({ json: [] }),
  );
  await p.route("**/api/workbench/policies/*/retest", (route) =>
    route.fulfill({ json: retestSpec }),
  );
  await p.goto(base + "/compare/?retest=" + "b".repeat(32));
  await p
    .getByRole("region", { name: "Imported evaluation settings", exact: true })
    .waitFor();
  assert.equal(
    await p
      .getByRole("button", { name: "Validate evaluation", exact: true })
      .isVisible(),
    true,
  );
  await p.getByText("original-policy: motion", { exact: true }).waitFor();
  await p.getByText("updated-checkpoint: motion", { exact: true }).waitFor();
  checks.push(
    "retest_links_open_resolved_policies_seeds_and_budget_for_review",
  );
  await p.close();
  p = await page();
  const systemReport = {
    schema: "robogogogo-system-check-v1",
    application_version: "test",
    python_version: "3.12",
    platform: "linux",
    architecture: "x86_64",
    ready: true,
    checks: [
      {
        id: "core",
        label: "Workbench Python dependencies",
        status: "ok",
        message: "Core imports succeeded.",
      },
    ],
    runtimes: [
      {
        id: "ufactory",
        state: "incomplete",
        message: "Rerun the workflow to repair setup.",
      },
    ],
    checked_runtime: null,
    gpu: { available: false, devices: [] },
    scope: "Imports do not establish model task performance.",
  };
  await p.route("**/api/workbench/system-check*", (route) =>
    route.fulfill({
      json: route.request().url().includes("runtime=")
        ? {
            ...systemReport,
            ready: false,
            checks: [
              ...systemReport.checks,
              {
                id: "selected_runtime",
                label: "Runtime: ufactory",
                status: "error",
                message: "Runtime setup incomplete.",
              },
            ],
            checked_runtime: {
              id: "ufactory",
              state: "incomplete",
              message: "Runtime setup incomplete.",
            },
          }
        : systemReport,
    }),
  );
  await p.route("**/api/workbench/connections", (route) =>
    route.fulfill({ json: [] }),
  );
  await p.route("**/api/workbench/jobs", (route) =>
    route.fulfill({ json: [] }),
  );
  const diagnosticJob = {
    ...job("6", "Installation self-test"),
    status: "succeeded",
    nodes: {},
  };
  let testsSubmitted = 0;
  await p.route("**/api/workbench/self-test", (route) => {
    testsSubmitted++;
    return route.fulfill({ json: diagnosticJob, status: 202 });
  });
  await p.goto(base + "/settings/#diagnostics");
  const diagnostics = p.getByRole("region", {
    name: "Installation diagnostics",
    exact: true,
  });
  await diagnostics
    .getByText(
      "No NVIDIA GPU reported. Recorded examples and CPU workflows remain available.",
      { exact: true },
    )
    .waitFor();
  await diagnostics
    .getByRole("button", {
      name: "Check selected runtime imports",
      exact: true,
    })
    .click();
  await diagnostics
    .getByText("ufactory: Runtime setup incomplete.", { exact: true })
    .waitFor();
  assert.equal(
    await diagnostics
      .getByRole("button", {
        name: "Run recorded workflow self-test",
        exact: true,
      })
      .isEnabled(),
    true,
  );
  await diagnostics
    .getByRole("button", {
      name: "Run recorded workflow self-test",
      exact: true,
    })
    .click();
  await diagnostics
    .getByText(
      "Recorded archive, workflow execution and report generation passed. Fresh physics and model inference were not tested.",
      { exact: true },
    )
    .waitFor();
  assert.equal(testsSubmitted, 1);
  checks.push(
    "installation_diagnostics_keep_optional_runtime_failure_separate_from_offline_self_test",
  );
  await p.close();
  assert.deepEqual(errors, []);
  console.log(JSON.stringify({ checks, page_errors: errors }, null, 2));
} finally {
  await browser.close();
}
