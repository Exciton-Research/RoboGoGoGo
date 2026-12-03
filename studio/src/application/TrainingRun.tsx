"use client";

import { useEffect, useState } from "react";
import { api } from "../workbench/client";
import type { Graph, Preset } from "../workbench/types";
import { useResource } from "./useResource";
import styles from "./application.module.css";
import SourceBadge from "./SourceBadge";
import TrainingCurves from "./TrainingCurves";
import ResearchEvaluation from "./ResearchEvaluation";
import { downloadText, durationLabel, numberLabel } from "./researchMetrics";
import research from "./research.module.css";
import local from "./online.module.css";

type Evaluation = {
  successes: number;
  trials: number;
  mean_return: number;
  seeds: number[];
};
type Run = {
  id: string;
  status: string;
  message: string;
  error: string | null;
  resume_from: string | null;
  request: {
    algorithm?: string;
    steps: number;
    workers: number;
    seed: number;
    learning_starts: number;
    environment: { backend: string; task: string; robots: string[] };
  };
  progress?: {
    steps: number;
    updates?: number;
    elapsed_seconds?: number;
    status?: string;
  };
  can_resume: boolean;
  checkpoint_steps: number | null;
  baseline_evaluation: Evaluation | null;
  final_evaluation: Evaluation | null;
  evidence_warnings?: string[];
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
function phase(run: Run) {
  if (run.status === "queued") return "Waiting for a worker";
  if (run.status === "setting_up") return "Preparing the learning environment";
  if (run.status === "cancelling") return "Stopping the experiment";
  if (
    run.status === "exporting" ||
    (run.status === "running" && run.progress?.status === "completed")
  )
    return "Saving your policy";
  if (run.status === "completed") return "Experiment finished";
  if (run.status === "cancelled")
    return run.checkpoint_steps === null
      ? "Stopped before a checkpoint was saved"
      : "Stopped · checkpoint saved";
  if (run.status === "failed") return "Experiment needs attention";
  if (run.status === "interrupted") return "Experiment interrupted";
  if (!run.baseline_evaluation)
    return "Preparing and evaluating the starting policy";
  if ((run.progress?.steps ?? 0) < run.request.learning_starts)
    return "Collecting the first practice attempts";
  return "Practising and learning";
}
export default function TrainingRun({
  identity,
  presets,
}: {
  identity: string;
  presets: Preset[];
}) {
  const resource = useResource<Run>(
    `/online-training/${encodeURIComponent(identity)}`,
  );
  const run = resource.data;
  const [busy, setBusy] = useState(false),
    [error, setError] = useState(""),
    [extra, setExtra] = useState(1024);
  const [initialized, setInitialized] = useState("");
  useEffect(() => {
    if (run && initialized !== run.id) {
      setExtra(
        Math.max(run.request.workers, Math.min(run.request.steps, 250000)),
      );
      setInitialized(run.id);
    }
  }, [run, initialized]);
  const running = !!run && active.has(run.status);
  useEffect(() => {
    if (!running) return;
    const t = setInterval(() => void resource.refresh().catch(() => {}), 2000);
    return () => clearInterval(t);
  }, [running, resource.refresh]);
  const action = async (fn: () => Promise<unknown>) => {
    setBusy(true);
    setError("");
    try {
      await fn();
      await resource.refresh();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const open = async (simulate: boolean) => {
    const imported = await api<{ id: string; graph: Graph }>(
      `/online-training/${identity}/open`,
      {},
    );
    if (simulate) {
      const job = await api<{ id: string }>("/jobs", imported.graph);
      location.assign(`/simulate/?job=${job.id}`);
    } else location.assign(`/workbench/?policy=${imported.id}`);
  };
  if (!run)
    return (
      <section>
        <h1>Your training experiment</h1>
        {resource.loading ? (
          <p role="status">Loading saved experiment…</p>
        ) : (
          <div role="alert">
            <p>{resource.error || "This experiment could not be found."}</p>
            <button
              className={styles.secondaryButton}
              onClick={() => void resource.refresh().catch(() => {})}
            >
              Retry loading experiment
            </button>
          </div>
        )}
        <a href="/runs/">Back to Runs</a>
      </section>
    );
  const task = presets.find(
    (p) =>
      p.config.backend === run.request.environment.backend &&
      p.config.task === run.request.environment.task &&
      JSON.stringify(p.config.robots) ===
        JSON.stringify(run.request.environment.robots),
  );
  const count = run.progress?.steps ?? 0,
    base = run.baseline_evaluation,
    final = run.final_evaluation;
  const updates = run.progress?.updates ?? run.metrics.at(-1)?.updates;
  const saved = run.checkpoint_steps ?? null;
  const total = saved === null ? null : saved + extra;
  const validExtra =
    Number.isInteger(extra) &&
    extra >= run.request.workers &&
    extra % run.request.workers === 0 &&
    total !== null &&
    total <= 100000000;
  const equalSeeds = !!(
    base &&
    final &&
    JSON.stringify(base.seeds) === JSON.stringify(final.seeds)
  );
  const nativeSummary = final
    ? final.successes === 0
      ? "No task success in the final tests"
      : `${final.successes} of ${final.trials} test attempts succeeded`
    : running
      ? "The final task evaluation is not available yet"
      : "No final evaluation was recorded for this checkpoint. Run it in simulation to test it.";
  let change = "";
  if (base && final && equalSeeds) {
    const before = base.successes / base.trials,
      after = final.successes / final.trials;
    change =
      after > before
        ? "Success increased in these test attempts."
        : after < before
          ? "Success declined in these test attempts."
          : "Task success did not increase in these test attempts.";
  }
  return (
    <>
      <section className={styles.intro}>
        <span className={styles.eyebrow}>TRAINING EXPERIMENT</span>
        <SourceBadge origin="workspace">
          Your workspace · training experiment
        </SourceBadge>
        <h1>
          {task?.name ??
            `${run.request.environment.robots.join(" + ")} · ${run.request.environment.task}`}
        </h1>
        <p>{phase(run)}</p>
        <div className={research.runMeta}>
          <code>Run {identity}</code>
          <button
            className={styles.secondaryButton}
            onClick={() =>
              void navigator.clipboard
                .writeText(identity)
                .catch(() =>
                  setError(
                    "Could not copy the run ID; select and copy it above.",
                  ),
                )
            }
          >
            Copy run ID
          </button>
          <button
            className={styles.secondaryButton}
            onClick={() =>
              downloadText(
                JSON.stringify(
                  {
                    id: run.id,
                    status: run.status,
                    request: run.request,
                    progress: run.progress,
                    baseline_evaluation: base,
                    final_evaluation: final,
                  },
                  null,
                  2,
                ),
                `${identity}-experiment.json`,
              )
            }
          >
            Download experiment JSON
          </button>
        </div>
        <div className={styles.actions}>
          <a href="/runs/">All experiments</a>
          <a href="/train/">New experiment</a>
          {run.resume_from && (
            <a href={`/train/?run=${run.resume_from}`}>
              Starting checkpoint’s experiment
            </a>
          )}
        </div>
      </section>
      {!running && (run.status === "completed" || saved !== null) && (
        <section
          className={research.testPolicy}
          aria-label="Test saved checkpoint"
        >
          <h2>Test this checkpoint</h2>
          <p>
            {saved !== null
              ? `Saved at ${saved.toLocaleString()} interactions. `
              : "Saved policy ready. "}
            {run.request.environment.robots.join(" + ")} ·{" "}
            {run.request.environment.task}. The matching robot, controller and
            environment are selected automatically.
          </p>
          <button
            className={styles.primary}
            disabled={busy}
            onClick={() => void action(() => open(true))}
          >
            {busy ? "Opening simulation…" : "Run checkpoint in simulation"}
          </button>
          <p>
            A new native test and recording will appear in Simulate. Your
            training checkpoint stays unchanged.
          </p>
        </section>
      )}
      {running && (
        <p className={research.caption}>
          The simulation shortcut appears when the experiment finishes or is
          stopped with a complete checkpoint.
        </p>
      )}
      <article
        className={local.experiment}
        data-testid="online-training-run"
        data-run-id={identity}
      >
        <section aria-label="Experiment progress">
          <h2>{phase(run)}</h2>
          <p>{run.message}</p>
          <label className={local.progressLabel}>
            {count.toLocaleString()} of {run.request.steps.toLocaleString()}{" "}
            practice actions
            <progress
              aria-label="Online training progress"
              className={local.progress}
              value={count}
              max={run.request.steps}
            />
          </label>
          <dl className={research.stats}>
            <div>
              <dt>Interaction budget used</dt>
              <dd>{((count / run.request.steps) * 100).toFixed(1)}%</dd>
            </div>
            <div>
              <dt>Reported training elapsed</dt>
              <dd>{durationLabel(run.progress?.elapsed_seconds)}</dd>
            </div>
            <div>
              <dt>Optimizer updates</dt>
              <dd>{numberLabel(updates)}</dd>
            </div>
            <div>
              <dt>Simulation workers</dt>
              <dd>{run.request.workers}</dd>
            </div>
          </dl>
          <div className={local.outputs}>
            <div>
              <small>Starting evaluation</small>
              <strong>
                {base
                  ? `${base.successes}/${base.trials} successful attempts`
                  : "Waiting for the first tests"}
              </strong>
            </div>
            <div>
              <small>Saved progress</small>
              <strong>
                {saved === null
                  ? "Not saved yet"
                  : `${saved.toLocaleString()} actions`}
              </strong>
            </div>
            <div>
              <small>Final evaluation</small>
              <strong>
                {final
                  ? `${final.successes}/${final.trials} successful attempts`
                  : running
                    ? "Pending"
                    : "Not recorded"}
              </strong>
            </div>
          </div>
          {running && (
            <div className={local.actions}>
              <button
                className={styles.secondaryButton}
                disabled={busy || run.status === "cancelling"}
                onClick={() =>
                  void action(() =>
                    api(`/online-training/${identity}/cancel`, {}),
                  )
                }
              >
                {run.status === "cancelling"
                  ? "Stopping…"
                  : run.status === "queued"
                    ? "Cancel queued experiment"
                    : run.status === "setting_up"
                      ? "Cancel setup"
                      : count > 0
                        ? "Stop and save progress"
                        : "Cancel experiment"}
              </button>
              <p>
                Practice and evaluation continue on the server if you leave this
                page.
              </p>
            </div>
          )}
          {!running && saved !== null && (
            <p>
              Your checkpoint is saved at {saved.toLocaleString()} actions.
              Continuing starts a new experiment from it.
            </p>
          )}
          {run.error && (
            <p className={local.notice} role="alert">
              {run.error} Open the training log below for details.
            </p>
          )}
          {(error || resource.error) && (
            <div role="alert">
              <p>{error || resource.error}</p>
              <button
                className={styles.secondaryButton}
                onClick={() => void resource.refresh().catch(() => {})}
              >
                Refresh experiment
              </button>
            </div>
          )}
          {run.evidence_warnings?.map((w) => (
            <p role="alert" key={w} className={local.notice}>
              {w}
            </p>
          ))}
        </section>
        <TrainingCurves identity={identity} running={running} />
        <section className={local.section} aria-label="Training evaluation">
          <h2>
            {final
              ? "What did the policy achieve?"
              : running
                ? "How will improvement be checked?"
                : "Saved evaluation results"}
          </h2>
          <p data-testid="online-native-evaluation">{nativeSummary}</p>
          <ResearchEvaluation
            before={base}
            after={final}
            identity={identity}
            pending={running}
          />
          {(base || final) && (
            <div className={local.tableWrap}>
              <table>
                <thead>
                  <tr>
                    <th>Task evaluation</th>
                    <th>Before this experiment</th>
                    <th>After practice</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <th>Successful attempts</th>
                    <td>
                      {base
                        ? `${base.successes} / ${base.trials}`
                        : "Not available"}
                    </td>
                    <td>
                      {final
                        ? `${final.successes} / ${final.trials}`
                        : running
                          ? "Pending"
                          : "Not recorded"}
                    </td>
                  </tr>
                  <tr>
                    <th>Average simulator reward</th>
                    <td>
                      {base ? base.mean_return.toFixed(3) : "Not available"}
                    </td>
                    <td>
                      {final
                        ? final.mean_return.toFixed(3)
                        : running
                          ? "Pending"
                          : "Not recorded"}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          )}
          {(base || final) && (
            <p className={research.caption}>
              Evaluation seeds · before:{" "}
              {base?.seeds.join(", ") ?? "not available"} · after:{" "}
              {final?.seeds.join(", ") ??
                (running ? "pending" : "not recorded")}
            </p>
          )}
          {change && <p>{change}</p>}
          {base && final && !equalSeeds && (
            <p>
              The evaluation starting seeds differ; this is not a matched
              before/after comparison.
            </p>
          )}
          <p>
            Task success uses the simulator’s original test. Rewards and
            learning loss describe training; they do not establish that the task
            was learned.
          </p>
          {run.request.steps <= 4096 && (
            <p className={local.notice}>
              This short experiment checks the training path. A small number of
              test attempts cannot establish reliable task performance.
            </p>
          )}
          {run.status === "completed" && (
            <div className={local.actions}>
              {run.request.environment.backend === "robosuite" &&
                run.request.environment.task.startsWith("PickPlace") && (
                  <button
                    className={styles.secondaryButton}
                    disabled={busy}
                    onClick={() =>
                      void action(async () => {
                        const e = await api<{ id: string }>(
                          `/online-training/${identity}/physics-evaluate`,
                          {},
                        );
                        location.assign(
                          `/compare/?evaluation=${e.id}#evaluations`,
                        );
                      })
                    }
                  >
                    Test physical changes
                  </button>
                )}
              <button
                className={styles.secondaryButton}
                disabled={busy}
                onClick={() => void action(() => open(false))}
              >
                Advanced editor
              </button>
            </div>
          )}
        </section>
        {run.can_resume && saved !== null && run.request.steps < 100000000 && (
          <section className={local.section} aria-label="Continue training">
            <h2>Continue practising</h2>
            <p>
              Keep this checkpoint and add more practice in a new experiment.
            </p>
            <label className={local.budget}>
              Additional practice actions
              <input
                aria-label="Additional practice actions"
                type="number"
                min={run.request.workers}
                step={run.request.workers}
                max={100000000 - saved}
                value={Number.isFinite(extra) ? extra : ""}
                onChange={(e) => setExtra(Number(e.target.value))}
              />
            </label>
            <p>
              {saved.toLocaleString()} saved +{" "}
              {Number.isFinite(extra) ? extra.toLocaleString() : "…"} additional
              = {validExtra ? total!.toLocaleString() : "…"} total actions.
            </p>
            <button
              className={styles.primary}
              disabled={busy || !validExtra}
              onClick={() =>
                void action(async () => {
                  const resumed = await api<{ id: string }>(
                    `/online-training/${identity}/resume`,
                    { steps: total },
                  );
                  location.assign(`/train/?run=${resumed.id}`);
                })
              }
            >
              Continue from checkpoint
            </button>
          </section>
        )}
        <details className={local.section}>
          <summary>Experiment details and learning statistics</summary>
          <dl className={local.facts}>
            <dt>Learning method</dt>
            <dd>{run.request.algorithm === "tdmpc2" ? "TD-MPC2" : "SAC"}</dd>
            <dt>Simulation workers</dt>
            <dd>{run.request.workers}</dd>
            <dt>Training seed</dt>
            <dd>{run.request.seed}</dd>
            <dt>Optimizer updates</dt>
            <dd>
              {updates === undefined
                ? "Not reported"
                : updates.toLocaleString()}
            </dd>
          </dl>
          <pre className={local.log}>
            {JSON.stringify(run.request, null, 2)}
          </pre>
        </details>
        <details className={local.section} open={run.status === "failed"}>
          <summary>Training log</summary>
          <pre className={local.log}>
            {run.log_tail || "No worker output yet."}
          </pre>
        </details>
      </article>
    </>
  );
}
