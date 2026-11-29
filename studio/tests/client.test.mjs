import test from "node:test";
import assert from "node:assert/strict";
import { api } from "../src/workbench/client.ts";

test("API client preserves connection verbs and sends plain comparison payloads", async () => {
  const calls = [],
    original = globalThis.fetch;
  globalThis.fetch = async (url, options) => {
    calls.push({ url, ...options });
    return Response.json({ ok: true });
  };
  try {
    await api(
      "/connections/openai",
      { key: "local-fixture", model: "test" },
      "PUT",
    );
    await api("/connections/openai", undefined, "DELETE");
    await api("/comparisons", { jobs: ["a", "b"] });
    assert.deepEqual(
      calls.map((c) => c.method),
      ["PUT", "DELETE", "POST"],
    );
    assert.deepEqual(JSON.parse(calls[0].body), {
      key: "local-fixture",
      model: "test",
    });
    assert.equal(calls[1].body, undefined);
    assert.deepEqual(JSON.parse(calls[2].body), { jobs: ["a", "b"] });
  } finally {
    globalThis.fetch = original;
  }
});
