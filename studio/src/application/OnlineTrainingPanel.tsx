"use client";

import { useCallback, useEffect, useState } from "react";
import { api } from "../workbench/client";
import type { Graph, Preset } from "../workbench/types";
import styles from "./application.module.css";
import local from "./online.module.css";

type Evaluation = { successes: number; trials: number; mean_return: number };
type LearningRun = {
  id: string;
  status: string;
  message: string;
  error: string | null;
  request: {
    steps: number;
    workers: number;
    seed: number;
    environment: { task: string; robots: string[] };
  };
  progress?: {
    steps: number;
    target_steps: number;
    elapsed_seconds?: number;
    evaluation?: Evaluation;
  };
  can_resume: boolean;
  log_tail?: string;
  metrics: Record<string, number>[];
};
const active = new Set([
  "queued",
  "setting_up",
  "running",
  "cancelling",
  "exporting",
]);

function LossChart({ metrics }: { metrics: Record<string, number>[] }) {
  const values = metrics
    .map((row) => row["train/critic_loss"])
    .filter(Number.isFinite);
  if (values.length < 2) return null;
  const low = Math.min(...values),
    high = Math.max(...values);
  const points = values
    .map(
      (v, i) =>
        `${(i * 300) / (values.length - 1)},${65 - ((v - low) * 60) / Math.max(high - low, 1e-12)}`,
    )
    .join(" ");
  return (
    <figure className={local.chart}>
      <figcaption>Recent critic loss</figcaption>
      <svg
        viewBox="0 0 300 70"
        role="img"
        aria-label="Recent critic loss during online training"
      >
        <polyline
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          points={points}
        />
      </svg>
    </figure>
  );
}

export default function OnlineTrainingPanel({
  presets,
}: {
  presets: Preset[];
}) {
  const choices = presets.filter(
    (p) =>
      ["robosuite", "gym-robotics"].includes(String(p.config.backend)) &&
      !(p.config.kwargs as Record<string, unknown> | undefined)?.policy_profile,
  );
  const [preset, setPreset] = useState("");
  const [steps, setSteps] = useState(250000);
  const [workers, setWorkers] = useState(4);
  const [seed, setSeed] = useState(0);
  const [evaluations, setEvaluations] = useState(5);
  const [dense, setDense] = useState(true);
  const [her, setHer] = useState(false);
  const [runs, setRuns] = useState<LearningRun[]>([]);
  const [error, setError] = useState("");
  const [pollError, setPollError] = useState("");
  const [busy, setBusy] = useState(false);
  const selected =
    choices.find((p) => p.id === preset) ??
    choices.find((p) => (p.config.robots as string[])?.includes("Kinova3")) ??
    choices[0];
  const refresh = useCallback(
    async () => setRuns(await api<LearningRun[]>("/online-training")),
    [],
  );
  useEffect(() => {
    const requested = new URL(location.href).searchParams.get("train");
    if (requested) setPreset(requested);
  }, []);
  useEffect(() => {
    let live = true;
    const update = async () => {
      try {
        const value = await api<LearningRun[]>("/online-training");
        if (live) {
          setRuns(value);
          setPollError("");
        }
      } catch (failure) {
        if (live) setPollError((failure as Error).message);
      }
    };
    void update();
    const timer = setInterval(() => void update(), 2000);
    return () => {
      live = false;
      clearInterval(timer);
    };
  }, []);
  const perform = async (operation: () => Promise<unknown>) => {
    setBusy(true);
    setError("");
    try {
      await operation();
      await refresh();
    } catch (failure) {
      setError((failure as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const start = async () => {
    if (!selected) return;
    const environment = structuredClone(selected.config);
    if (environment.backend === "robosuite")
      environment.kwargs = {
        ...(environment.kwargs as object),
        reward_shaping: dense,
      };
    await api("/online-training", {
      environment,
      steps,
      workers,
      seed,
      eval_seeds: Array.from({ length: evaluations }, (_, i) => 200000 + i),
      her,
      normalize: !her,
      learning_starts: her
        ? Math.max(1000, Number(environment.max_steps ?? 400) * workers)
        : 1000,
    });
  };
  const open = async (run: LearningRun, simulate: boolean) => {
    const value = await api<{ id: string; graph: Graph }>(
      `/online-training/${run.id}/open`,
      {},
    );
    if (simulate) {
      const job = await api<{ id: string }>("/jobs", value.graph);
      location.assign(`/workbench/?job=${job.id}`);
    } else location.assign(`/workbench/?policy=${value.id}`);
  };
  const goalTask =
    selected?.config.backend === "gym-robotics" &&
    /^(Fetch|Hand)/.test(String(selected.config.task));
  const warmup = her
    ? Math.max(1000, Number(selected?.config.max_steps ?? 400) * workers)
    : 1000;
  const minimumBudget = Math.ceil(warmup / workers) * workers + workers;
  return (
    <section
      className={styles.section}
      id="online-training"
      aria-label="Learn through interaction"
    >
      <h2>Learn through interaction</h2>
      <p>
        Train a policy by trying actions in native simulation. SAC learns from
        rewards and failed attempts; no demonstration dataset is required.
      </p>
      <p>
        These policies use simulator robot and object state. Camera recordings
        are for inspection. Task success is evaluated separately from training
        reward.
      </p>
      <form
        className={local.form}
        onSubmit={(event) => {
          event.preventDefault();
          void perform(start);
        }}
      >
        <label>
          Robot and task
          <select
            aria-label="Online training task"
            value={selected?.id ?? ""}
            onChange={(event) => {
              setPreset(event.target.value);
              setHer(false);
              const url = new URL(location.href);
              url.searchParams.set("train", event.target.value);
              url.hash = "online-training";
              history.replaceState(null, "", url);
            }}
          >
            {choices.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>
        </label>
        <label>
          Interaction budget
          <input
            aria-label="Interaction budget"
            type="number"
            min={minimumBudget}
            max="100000000"
            step={workers}
            value={steps}
            onChange={(e) => setSteps(Number(e.target.value))}
            required
          />
        </label>
        <label>
          Simulation workers
          <input
            aria-label="Simulation workers"
            type="number"
            min="1"
            max="16"
            value={workers}
            onChange={(e) => {
              const count = Math.max(
                1,
                Math.min(16, Number(e.target.value) || 1),
              );
              setWorkers(count);
              setSteps(
                (previous) =>
                  Math.ceil(
                    Math.max(
                      previous,
                      her
                        ? Number(selected?.config.max_steps ?? 400) * count +
                            count
                        : 1000 + count,
                    ) / count,
                  ) * count,
              );
            }}
            required
          />
        </label>
        <label>
          Training seed
          <input
            aria-label="Online training seed"
            type="number"
            min="0"
            max="99980"
            value={seed}
            onChange={(e) => setSeed(Number(e.target.value))}
            required
          />
        </label>
        <label>
          Evaluation episodes
          <input
            aria-label="Evaluation episodes"
            type="number"
            min="1"
            max="100"
            value={evaluations}
            onChange={(e) => setEvaluations(Number(e.target.value))}
            required
          />
        </label>
        {selected?.config.backend === "robosuite" && (
          <label className={local.check}>
            <input
              type="checkbox"
              checked={dense}
              onChange={(e) => setDense(e.target.checked)}
            />
            Native shaped training reward
          </label>
        )}
        {goalTask && (
          <label className={local.check}>
            <input
              type="checkbox"
              checked={her}
              onChange={(e) => {
                setHer(e.target.checked);
                if (e.target.checked)
                  setSteps(
                    (previous) =>
                      Math.ceil(
                        Math.max(
                          previous,
                          Number(selected?.config.max_steps ?? 400) * workers +
                            workers,
                        ) / workers,
                      ) * workers,
                  );
              }}
            />
            Hindsight goal replay (HER)
          </label>
        )}
        <button
          className={styles.primary}
          disabled={busy || !selected}
          type="submit"
        >
          Start online training
        </button>
      </form>
      <p>
        First use prepares a separate CPU learning runtime. Larger budgets can
        take substantial time. Stop a run to retain its last complete
        checkpoint, then resume with a larger total budget.
      </p>
      {(error || pollError) && <p role="alert">{error || pollError}</p>}
      <div className={`${styles.grid} ${styles.twoColumns}`}>
        {runs.map((run) => {
          const count = run.progress?.steps ?? 0;
          const evaluation = run.progress?.evaluation;
          return (
            <article
              className={styles.card}
              key={run.id}
              data-testid="online-training-run"
              data-run-id={run.id}
            >
              <div className={styles.cardContent}>
                <span className={styles.tag}>{run.status}</span>
                <h3>
                  {run.request.environment.robots.join(" + ")} ·{" "}
                  {run.request.environment.task}
                </h3>
                <p>{run.message}</p>
                <label>
                  {count.toLocaleString()} /{" "}
                  {run.request.steps.toLocaleString()} interaction steps
                  <progress
                    style={{ display: "block", width: "100%", marginTop: 8 }}
                    aria-label="Online training progress"
                    max={run.request.steps}
                    value={count}
                  />
                </label>
                <p>
                  {run.request.workers} workers · seed {run.request.seed}
                </p>
                {evaluation && (
                  <p data-testid="online-native-evaluation">
                    Native task success: {evaluation.successes}/
                    {evaluation.trials} · mean return{" "}
                    {evaluation.mean_return.toFixed(3)}
                  </p>
                )}
                <LossChart metrics={run.metrics} />
                {run.status === "completed" && (
                  <p>
                    Training completed. The saved success count describes what
                    the robot actually achieved.
                  </p>
                )}
                {run.error && <p role="alert">{run.error}</p>}
                <div className={styles.actions}>
                  {active.has(run.status) && (
                    <button
                      className={styles.secondaryButton}
                      disabled={busy || run.status === "cancelling"}
                      onClick={() =>
                        void perform(() =>
                          api(`/online-training/${run.id}/cancel`, {}),
                        )
                      }
                    >
                      Stop and checkpoint
                    </button>
                  )}
                  {run.can_resume && run.request.steps < 100000000 && (
                    <button
                      className={styles.secondaryButton}
                      disabled={busy}
                      onClick={() =>
                        void perform(() =>
                          api(`/online-training/${run.id}/resume`, {
                            steps: Math.min(100000000, run.request.steps * 2),
                          }),
                        )
                      }
                    >
                      Resume with twice the budget
                    </button>
                  )}
                  {run.status === "completed" && (
                    <>
                      <button
                        className={styles.primary}
                        disabled={busy}
                        onClick={() => void perform(() => open(run, true))}
                      >
                        Run learned policy
                      </button>
                      <button
                        className={styles.secondaryButton}
                        disabled={busy}
                        onClick={() => void perform(() => open(run, false))}
                      >
                        Open learned policy
                      </button>
                    </>
                  )}
                </div>
                <details>
                  <summary>Training log</summary>
                  <pre className={local.log}>
                    {run.log_tail ?? "Waiting for worker output…"}
                  </pre>
                </details>
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}
