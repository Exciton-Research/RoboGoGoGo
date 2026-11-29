import test from "node:test";
import assert from "node:assert/strict";
import { taskGoal, withDefaultGoal } from "../src/workbench/goals.ts";

const catalog = {
  presets: [
    {
      id: "ur5e-lift",
      config: { instruction: "Lift the cube off the table." },
    },
    {
      id: "openvla-libero",
      config: { instruction: "Move the black bowl onto the plate." },
    },
  ],
};
const node = (id, type, parameters = {}) => ({
  id,
  type,
  parameters,
  position: { x: 0, y: 0 },
});
const edge = (source, target, port) => ({
  id: `${source}-${target}-${port}`,
  source,
  target,
  source_port: port,
  target_port: port,
});
const live = () => ({
  schema: "robogogogo-workflow-v1",
  name: "Old saved draft",
  nodes: [
    node("task", "task", { preset: "ur5e-lift" }),
    node("policy", "policy"),
    node("simulate", "rollout"),
  ],
  edges: [
    edge("task", "simulate", "task"),
    edge("policy", "simulate", "policy"),
  ],
});

test("old drafts gain a connected default Goal without changing their saved graph", () => {
  const original = live();
  const result = withDefaultGoal(original, catalog);
  assert.equal(original.nodes.length, 3);
  assert.equal(original.edges.length, 2);
  assert.equal(taskGoal(result, "task").text, "Lift the cube off the table.");
  assert.equal(taskGoal(result, "task").policy.id, "policy");
});

test("default migration preserves legacy instructions and existing custom Goals", () => {
  const original = live();
  original.nodes[1].parameters.instruction = "Try something different.";
  const result = withDefaultGoal(original, catalog);
  assert.equal(taskGoal(result, "task").text, "Try something different.");
  result.nodes.find((n) => n.type === "goal").parameters.text =
    "A user-edited goal.";
  assert.equal(withDefaultGoal(result, catalog), result);
  assert.equal(taskGoal(result, "task").text, "A user-edited goal.");
});

test("recorded workflows gain a draft Goal while playback connections stay unchanged", () => {
  const original = {
    schema: "robogogogo-workflow-v1",
    name: "Recorded demo",
    nodes: [
      node("sample", "sample", { sample: "openvla" }),
      node("inspect", "report"),
    ],
    edges: [edge("sample", "inspect", "run")],
  };
  const result = withDefaultGoal(original, catalog);
  assert.equal(
    result.nodes.find((n) => n.type === "goal").parameters.text,
    "Move the black bowl onto the plate.",
  );
  assert.deepEqual(result.edges, original.edges);
});
