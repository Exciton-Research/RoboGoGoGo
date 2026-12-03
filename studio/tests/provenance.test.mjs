import assert from "node:assert/strict";
import test from "node:test";
import {
  graphOrigin,
  selectionOrigin,
  statusLabel,
  activeStatuses,
} from "../src/application/provenance.ts";
const graph = (...types) => ({ nodes: types.map((type) => ({ type })) });
test("replaying examples never becomes a fresh workspace result", () => {
  assert.equal(graphOrigin(graph("sample", "report", "dataset")), "example");
  assert.equal(graphOrigin(graph("task", "model", "rollout")), "workspace");
  assert.equal(graphOrigin(graph("sample", "rollout")), "mixed");
  assert.equal(graphOrigin(graph("selection", "dataset")), "unknown");
  assert.equal(graphOrigin(null), "unknown");
});
test("curated data retains mixed and unverified source semantics", () => {
  assert.equal(selectionOrigin(["example", "example"]), "example");
  assert.equal(selectionOrigin(["example", "workspace"]), "mixed");
  assert.equal(selectionOrigin(["workspace", "unknown"]), "unknown");
  assert.equal(selectionOrigin([]), "unknown");
});
test("execution status never claims native task success and all active phases count", () => {
  assert.equal(statusLabel("succeeded"), "Finished");
  for (const status of [
    "queued",
    "setting_up",
    "running",
    "exporting",
    "cancelling",
  ])
    assert(activeStatuses.has(status));
  for (const status of ["failed", "completed", "interrupted", "cancelled"])
    assert(!activeStatuses.has(status));
});
