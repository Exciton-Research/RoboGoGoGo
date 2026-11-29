import test from "node:test";
import assert from "node:assert/strict";
import {
  PRIMARY_NAVIGATION,
  TOOLS,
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
    ["/examples/panda/", "", "examples"],
    ["/simulation/", "", "examples"],
    ["/hardware/", "", "examples"],
    ["/help/", "", "help"],
  ])
    assert.equal(navigationSection(path, hash), expected);
});

test("optional examples have explicit launchers and separate default ports", () => {
  assert.deepEqual(
    Object.values(TOOLS).map((tool) => tool.port),
    [8765, 8766, 8767],
  );
  assert.equal(TOOLS.panda.path, "/examples/panda/");
  assert.equal(TOOLS.panda.commands.at(-1), "robogogogo-demo");
  assert.equal(
    TOOLS.prototype.commands.at(-1),
    "JAX_PLATFORMS=cpu robogogogo-studio",
  );
});
