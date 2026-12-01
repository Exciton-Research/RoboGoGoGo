import test from "node:test";
import assert from "node:assert/strict";
import {
  workbenchUrl,
  selectionChanged,
  workflowContent,
} from "../src/workbench/location.ts";
const graph = {
  schema: "robogogogo-workflow-v1",
  name: "Test",
  nodes: [
    {
      id: "task",
      type: "task",
      position: { x: 0, y: 0 },
      parameters: {
        config: {
          backend: "libero",
          task: "libero_spatial/0",
          robots: ["Panda"],
        },
      },
    },
    {
      id: "model",
      type: "model",
      position: { x: 0, y: 100 },
      parameters: {
        recipe: "smolvla-libero",
        checkpoint: "/private/local/path",
      },
    },
  ],
  edges: [],
};
const catalog = { presets: [] };
test("location identifies selections without embedding paths or resetting the host", () => {
  const url = workbenchUrl(
    "http://localhost:8765/workbench/?template=vla&planner=openai&custom=keep#library",
    graph,
    catalog,
    "abc",
    "model",
    "123",
  );
  assert.equal(url.origin, "http://localhost:8765");
  for (const [key, value] of Object.entries({
    draft: "abc",
    node: "model",
    job: "123",
    backend: "libero",
    task: "libero_spatial/0",
    robot: "Panda",
    model: "smolvla-libero",
    custom: "keep",
  }))
    assert.equal(url.searchParams.get(key), value);
  assert.equal(url.hash, "#library");
  assert.equal(url.searchParams.has("template"), false);
  assert.equal(url.searchParams.has("planner"), false);
  assert.equal(url.href.includes("private"), false);
});
test("selecting another node creates history, saving only a draft does not", () => {
  const first = workbenchUrl(
    "http://localhost:8765/workbench/",
    graph,
    catalog,
    "abc",
    "task",
    null,
  );
  const node = workbenchUrl(first.href, graph, catalog, "abc", "model", null);
  assert(selectionChanged(first, node));
  const draft = workbenchUrl(first.href, graph, catalog, "def", "task", null);
  assert.equal(selectionChanged(first, draft), false);
  const removed = workbenchUrl(node.href, graph, catalog, "def", null, null);
  assert.equal(removed.searchParams.has("node"), false);
});
test("moving nodes preserves the association with recorded execution", () => {
  const moved = structuredClone(graph);
  moved.name = "New name";
  moved.nodes[0].position.x = 100;
  assert.equal(workflowContent(graph), workflowContent(moved));
  moved.nodes[1].parameters.recipe = "other";
  assert.notEqual(workflowContent(graph), workflowContent(moved));
});

test("run association ignores JSON object key ordering in saved drafts", () => {
  const copy = structuredClone(graph);
  copy.nodes[1].parameters = {
    checkpoint: "/private/local/path",
    recipe: "smolvla-libero",
  };
  assert.equal(workflowContent(graph), workflowContent(copy));
});
