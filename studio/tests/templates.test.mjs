import test from "node:test";
import assert from "node:assert/strict";
import { templateSections } from "../src/workbench/templates.ts";
test("starter templates precede GPU and experimental setups regardless of catalog order", () => {
  const values = [
    { id: "smolvla-transfer", category: "experimental" },
    { id: "pi05-libero", category: "models" },
    { id: "policy", category: "basics" },
    { id: "vla-demo", category: "basics" },
    { id: "smolvla-libero", category: "models" },
  ];
  const sections = templateSections(values);
  assert.deepEqual(
    sections.map((s) => s.title),
    ["Start here", "Run learned policies", "Experimental transfer"],
  );
  assert.deepEqual(
    sections.flatMap((s) => s.templates.map((t) => t.id)),
    ["vla-demo", "policy", "smolvla-libero", "pi05-libero", "smolvla-transfer"],
  );
  assert.equal(values[0].id, "smolvla-transfer");
});
