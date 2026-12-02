import test from "node:test";
import assert from "node:assert/strict";
import {
  PRIMARY_NAVIGATION,
  navigationSection,
} from "../src/application/navigation.ts";

test("main navigation keeps asset and run views within the workbench", () => {
  assert.equal(
    PRIMARY_NAVIGATION.find((item) => item.id === "library").href,
    "/workbench/#library",
  );
  assert.equal(
    PRIMARY_NAVIGATION.find((item) => item.id === "runs").href,
    "/workbench/#runs",
  );
  for (const [path, hash, expected] of [
    ["/", "", "workbench"],
    ["/workbench/", "#library", "library"],
    ["/workbench/", "#runs", "runs"],
    ["/workbench/", "#workflows", "workbench"],
    ["/help/", "", "help"],
    ["/simulators/", "", "simulators"],
  ])
    assert.equal(navigationSection(path, hash), expected);
});
