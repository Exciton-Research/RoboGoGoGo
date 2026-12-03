import assert from "node:assert/strict";
import test from "node:test";
import {
  metricPoints,
  metricCsv,
  metricKeys,
  defaultMetric,
  numberLabel,
  durationLabel,
} from "../src/application/researchMetrics.ts";
test("curves use recorded irregular indices and preserve missing, zero and negative loss", () => {
  const rows = [
    { steps: 100, updates: 0, "train/critic_loss": -1 },
    { steps: 1000, updates: 3 },
    { steps: 1400, updates: 7, "train/critic_loss": 0 },
  ];
  assert.deepEqual(metricPoints(rows, "train/critic_loss", "steps"), [
    { x: 100, y: -1 },
    { x: 1000, y: null },
    { x: 1400, y: 0 },
  ]);
  assert.deepEqual(
    metricPoints(rows, "train/critic_loss", "updates").map((p) => p.x),
    [0, 3, 7],
  );
  assert.equal(metricKeys(rows).length, 1);
  assert.equal(
    defaultMetric(["train/critic_loss", "train/total_loss"]),
    "train/total_loss",
  );
});
test("CSV preserves exact numeric values and empty missing data, while quoting unsafe text", () => {
  const csv = metricCsv(
    [{ steps: 100, "train/critic_loss": -1 }, { steps: 1000 }],
    "train/critic_loss",
  );
  assert(csv.includes('100,,,"train/critic_loss",-1'));
  assert(csv.includes('1000,,,"train/critic_loss",\r\n'));
  assert(metricCsv([{ steps: 100 }], "=FORMULA").includes('"\'=FORMULA"'));
});
test("missing numbers never become zero and elapsed times have units", () => {
  assert.equal(numberLabel(undefined), "Not reported");
  assert.equal(numberLabel(NaN), "Not reported");
  assert.equal(numberLabel(0), "0");
  assert.equal(durationLabel(3661), "1h 1m");
  assert.equal(durationLabel(61), "1m 1s");
});
