import test from "node:test";
import assert from "node:assert/strict";
import {
  readTraining,
  trainingUrl,
  trainingErrors,
  trainingRequest,
  trainingTasks,
} from "../src/application/training.ts";
const task = {
  id: "kinova-groceries",
  name: "Kinova groceries",
  config: {
    backend: "robosuite",
    task: "PickPlace",
    robots: ["Kinova3"],
    instruction: "Sort groceries",
    max_steps: 400,
    kwargs: {},
  },
};
test("new training requires an explicit task and starts with an execution check", () => {
  const { settings } = readTraining("");
  assert.equal(settings.preset, "");
  assert.equal(settings.steps, 1024);
  assert.equal(settings.workers, 1);
  assert(trainingErrors(settings).length);
  assert.equal(
    trainingTasks([
      task,
      { ...task, config: { ...task.config, backend: "dm-control" } },
    ]).length,
    1,
  );
});
test("review links preserve the full experiment settings", () => {
  const { settings } = readTraining(
    "?train=kinova-groceries&algorithm=tdmpc2&plan=custom&steps=2000&workers=1&seed=7&evaluations=3&variation=1&physical=0&shaping=0",
  );
  const url = trainingUrl(settings, "review");
  assert.deepEqual(readTraining(new URL(url, "http://localhost").search), {
    settings,
    step: "review",
  });
  const request = trainingRequest(settings, task);
  assert.equal(request.algorithm, "tdmpc2");
  assert.equal(request.environment.kwargs.physics.observations, false);
  assert.deepEqual(request.environment.kwargs.physics.mass_scale, [0.5, 2]);
  assert.deepEqual(request.eval_seeds, [200000, 200001, 200002]);
  assert.equal(request.environment.kwargs.reward_shaping, false);
  assert(!("her" in request));
});
test("incompatible methods do not silently change the selected robot task", () => {
  const { settings } = readTraining("?train=fetch&algorithm=tdmpc2");
  const fetch = {
    ...task,
    id: "fetch",
    config: { ...task.config, backend: "gym-robotics", task: "FetchPush-v4" },
  };
  assert(trainingErrors(settings, fetch).some((e) => e.includes("robosuite")));
  assert.equal(settings.preset, "fetch");
  assert.throws(() => trainingRequest(settings, fetch));
});
test("invalid budgets and HER settings cannot be submitted", () => {
  const { settings } = readTraining("?train=kinova-groceries");
  assert.throws(() => trainingRequest({ ...settings, steps: 1000 }, task));
  assert.throws(() =>
    trainingRequest({ ...settings, workers: 3, steps: 1024 }, task),
  );
  assert.throws(() => trainingRequest({ ...settings, her: true }, task));
  assert.throws(() => trainingRequest({ ...settings, steps: NaN }, task));
});
