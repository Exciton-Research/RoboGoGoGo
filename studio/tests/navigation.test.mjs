import test from "node:test";
import assert from "node:assert/strict";
import {
  PRIMARY_NAVIGATION,
  navigationSection,
} from "../src/application/navigation.ts";

test("navigation follows user tasks and groups existing resource pages", () => {
  assert.deepEqual(
    PRIMARY_NAVIGATION.map((item) => item.label),
    ["Start", "Simulate", "Train", "Runs", "Library"],
  );
  for (const [path, hash, search, expected] of [
    ["/", "", "", "start"],
    ["/simulate/", "", "?job=123", "simulate"],
    ["/train/", "", "?run=123", "train"],
    ["/runs/", "", "", "runs"],
    ["/workbench/", "#library", "", "library"],
    ["/workbench/", "#runs", "", "runs"],
    ["/workbench/", "#workflows", "", "simulate"],
    ["/help/", "", "", "help"],
    ["/simulators/", "", "", "simulate"],
    ["/models/", "", "", "library"],
    ["/datasets/", "", "", "library"],
    ["/packages/", "", "", "library"],
    ["/models/", "#online-training", "", "train"],
    ["/models/", "", "?train=kinova-groceries", "train"],
    ["/compare/", "", "", "runs"],
    ["/settings/", "", "", "settings"],
  ])
    assert.equal(
      navigationSection(path, hash, search),
      expected,
      path + hash + search,
    );
});
