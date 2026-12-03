import type { Preset } from "../workbench/types.ts";

export type TrainingSettings = {
  preset: string;
  algorithm: string;
  plan: string;
  steps: number;
  workers: number;
  seed: number;
  evaluations: number;
  dense: boolean;
  physical: boolean;
  variation: boolean;
  her: boolean;
};
export type TrainingStep = "task" | "plan" | "review";
export const trainingTasks = (presets: Preset[]) =>
  presets.filter(
    (p) =>
      ["robosuite", "gym-robotics"].includes(String(p.config.backend)) &&
      !(p.config.kwargs as Record<string, unknown> | undefined)?.policy_profile,
  );
export const isPhysicalTask = (p?: Preset) =>
  p?.config.backend === "robosuite" &&
  String(p.config.task).startsWith("PickPlace");
export const isGoalTask = (p?: Preset) =>
  p?.config.backend === "gym-robotics" &&
  /^(Fetch|Hand)/.test(String(p.config.task));
export const alignSteps = (steps: number, workers: number) =>
  Math.ceil(steps / workers) * workers;
export function readTraining(search: string): {
  settings: TrainingSettings;
  step: TrainingStep;
} {
  const q = new URLSearchParams(search);
  const plan = q.get("plan") ?? (q.has("steps") ? "custom" : "check");
  const n = (key: string, fallback: number) =>
    q.has(key) ? Number(q.get(key)) : fallback;
  return {
    step: ["plan", "review"].includes(q.get("step") ?? "")
      ? (q.get("step") as TrainingStep)
      : "task",
    settings: {
      preset: q.get("train") ?? "",
      algorithm: q.get("algorithm") ?? "sac",
      plan,
      steps: n("steps", plan === "learn" ? 250000 : 1024),
      workers: n("workers", 1),
      seed: n("seed", 0),
      evaluations: n("evaluations", plan === "learn" ? 5 : 1),
      dense: q.get("shaping") !== "0",
      physical: q.get("physical") !== "0",
      variation: q.get("variation") === "1",
      her: q.get("her") === "1",
    },
  };
}
export function trainingUrl(s: TrainingSettings, step: TrainingStep) {
  const q = new URLSearchParams({
    step,
    train: s.preset,
    algorithm: s.algorithm,
    plan: s.plan,
    steps: String(s.steps),
    workers: String(s.workers),
    seed: String(s.seed),
    evaluations: String(s.evaluations),
    shaping: s.dense ? "1" : "0",
    physical: s.physical ? "1" : "0",
    variation: s.variation ? "1" : "0",
    her: s.her ? "1" : "0",
  });
  return "/train/?" + q.toString();
}
export function trainingErrors(s: TrainingSettings, task?: Preset) {
  const errors: string[] = [];
  if (!task) errors.push("Choose an available robot task.");
  if (!["sac", "tdmpc2"].includes(s.algorithm))
    errors.push("Choose a supported learning method in Advanced settings.");
  if (s.algorithm === "tdmpc2" && task?.config.backend !== "robosuite")
    errors.push(
      "TD-MPC2 needs a robosuite task. Choose SAC or select another task.",
    );
  if (
    !Number.isInteger(s.workers) ||
    s.workers < 1 ||
    s.workers > (s.algorithm === "tdmpc2" ? 1 : 16)
  )
    errors.push("Choose 1–16 simulation workers; TD-MPC2 uses one.");
  const warmup = s.her
    ? Math.max(1000, Number(task?.config.max_steps ?? 400) * s.workers)
    : 1000;
  if (
    !Number.isInteger(s.steps) ||
    s.steps <= warmup ||
    s.steps > 100000000 ||
    s.steps % s.workers !== 0
  )
    errors.push(
      `Allow more than ${warmup.toLocaleString()} practice actions, in multiples of the worker count (up to 100,000,000).`,
    );
  if (!Number.isInteger(s.seed) || s.seed < 0 || s.seed > 99980)
    errors.push("Choose a training seed from 0 to 99980.");
  if (
    !Number.isInteger(s.evaluations) ||
    s.evaluations < 1 ||
    s.evaluations > 100
  )
    errors.push("Choose 1–100 evaluation attempts.");
  if (s.her && (!isGoalTask(task) || s.algorithm !== "sac"))
    errors.push("Goal replay (HER) needs a Fetch or Hand goal task with SAC.");
  if (!["check", "learn", "custom"].includes(s.plan))
    errors.push("Choose a training plan.");
  return errors;
}
export function trainingRequest(s: TrainingSettings, task: Preset) {
  const errors = trainingErrors(s, task);
  if (errors.length) throw new Error(errors.join(" "));
  const environment = structuredClone(task.config);
  if (environment.backend === "robosuite")
    environment.kwargs = {
      ...(environment.kwargs as object),
      reward_shaping: s.dense,
    };
  if (isPhysicalTask(task))
    environment.kwargs = {
      ...(environment.kwargs as object),
      physics: {
        observations: s.physical,
        mass_scale: s.variation ? [0.5, 2] : 1,
        friction_scale: s.variation ? [0.5, 1.5] : 1,
      },
    };
  return {
    algorithm: s.algorithm,
    environment,
    steps: s.steps,
    workers: s.workers,
    seed: s.seed,
    eval_seeds: Array.from({ length: s.evaluations }, (_, i) => 200000 + i),
    ...(s.algorithm === "sac" ? { her: s.her, normalize: !s.her } : {}),
    learning_starts: s.her
      ? Math.max(1000, Number(environment.max_steps ?? 400) * s.workers)
      : 1000,
  };
}
