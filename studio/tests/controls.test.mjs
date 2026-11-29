import test from "node:test";
import assert from "node:assert/strict";
import { controlSummary, openVlaWorkflow } from "../src/workbench/controls.ts";

test("zero, random and motion controllers explicitly disclose that they ignore goals", () => {
  for (const kind of ["zero", "random", "motion"]) {
    const value = controlSummary(kind);
    assert.equal(value.baseline, true);
    assert.match(value.detail.toLowerCase(), /goal.*ignored|ignores the goal/);
  }
  assert.match(controlSummary("zero").title, /holds the robot still/);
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
