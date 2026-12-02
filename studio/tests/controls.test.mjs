import test from "node:test";
import assert from "node:assert/strict";
import {
  controlSummary,
  modelControlKind,
  openVlaWorkflow,
  workflowRunMode,
  modelBudgetAdvice,
} from "../src/workbench/controls.ts";

test("published budget advice follows the connected model and preserves a 400-step draft", () => {
  const graph = {
    nodes: [
      { id: "model", type: "model", parameters: { recipe: "toolhang" } },
      { id: "adapter", type: "adapter", parameters: {} },
      { id: "simulate", type: "rollout", parameters: { steps: 400 } },
    ],
    edges: [
      { source: "model", target: "adapter", target_port: "model" },
      { source: "adapter", target: "simulate", target_port: "policy" },
    ],
  };
  const catalog = {
    models: [{ id: "toolhang", name: "ToolHang", published_step_budget: 700 }],
  };
  assert.deepEqual(modelBudgetAdvice(graph, catalog), [
    { node: "simulate", name: "ToolHang", current: 400, published: 700 },
  ]);
  assert.equal(graph.nodes[2].parameters.steps, 400);
  graph.edges.pop();
  assert.deepEqual(modelBudgetAdvice(graph, catalog), []);
});

test("run purpose follows connected controls and does not mistake unused models for task policies", () => {
  const graph = {
    nodes: [
      { id: "motion", type: "policy", parameters: { kind: "motion" } },
      { id: "unused", type: "model", parameters: {} },
      { id: "simulate", type: "rollout", parameters: {} },
    ],
    edges: [{ source: "motion", target: "simulate", target_port: "policy" }],
  };
  assert.deepEqual(workflowRunMode(graph), {
    baselineOnly: true,
    hasBaseline: true,
    runLabel: "Run motion check",
  });
  graph.nodes.push({ id: "adapter", type: "adapter", parameters: {} });
  graph.edges[0].source = "adapter";
  assert.deepEqual(workflowRunMode(graph), {
    baselineOnly: false,
    hasBaseline: false,
    runLabel: "Run workflow",
  });
  graph.edges[0].source = "motion";
  graph.nodes.push({ id: "export", type: "dataset", parameters: {} });
  assert.equal(workflowRunMode(graph).runLabel, "Collect baseline data");
});

test("zero, random and motion controllers explicitly disclose that they ignore goals", () => {
  for (const kind of ["zero", "random", "motion"]) {
    const value = controlSummary(kind);
    assert.equal(value.baseline, true);
    assert.match(value.detail.toLowerCase(), /goal.*ignored|ignores the goal/);
  }
  assert.match(controlSummary("zero").title, /native baseline/);
  assert.equal(controlSummary("openvla").baseline, false);
});

test("choosing the supported VLA wires a real model and preserves the user's scene and goal", () => {
  const template = {
    schema: "robogogogo-workflow-v1",
    name: "OpenVLA",
    nodes: [
      { id: "task", type: "task", parameters: { preset: "example" } },
      {
        id: "model",
        type: "model",
        parameters: { recipe: "openvla-libero-spatial" },
      },
      { id: "goal", type: "goal", parameters: { text: "Default" } },
    ],
    edges: [
      { source: "model", target: "adapter", target_port: "model" },
      { source: "goal", target: "adapter", target_port: "goal" },
    ],
  };
  const catalog = { templates: [{ id: "vla", graph: template }] };
  const config = {
    backend: "libero",
    task: "libero_spatial/3",
    robots: ["Panda"],
    instruction: "Native example.",
    camera_size: [128, 128],
    kwargs: { init_state_index: 4 },
  };
  const result = openVlaWorkflow(catalog, config, "My different goal.");
  const task = result.nodes.find((n) => n.type === "task").parameters.config;
  assert.equal(task.task, "libero_spatial/3");
  assert.deepEqual(task.camera_size, [256, 256]);
  assert.equal(task.kwargs.init_state_index, 4);
  assert.equal(task.kwargs.settle_steps, 10);
  assert.equal(
    result.nodes.find((n) => n.type === "goal").parameters.text,
    "My different goal.",
  );
  assert.equal(template.nodes[2].parameters.text, "Default");
  assert.equal(config.camera_size[0], 128);
  assert.deepEqual(result.edges, template.edges);
  assert.throws(
    () =>
      openVlaWorkflow(catalog, { ...config, backend: "maniskill" }, "Anything"),
    /requires a LIBERO Spatial scene/,
  );
});

test("numeric-goal Panda policies retain their trained control identity", () => {
  assert.equal(modelControlKind("sb3-panda"), "sb3-panda");
  assert.equal(modelControlKind("vla-lerobot"), "recipe");
  const control = controlSummary(modelControlKind("sb3-panda"));
  assert.equal(control.baseline, false);
  assert.match(control.title, /numeric-goal Panda/);
  assert.match(control.detail, /goal text does not change the policy/);
});
