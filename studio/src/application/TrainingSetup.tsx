"use client";

import { useState } from "react";
import { Bot } from "lucide-react";
import { api } from "../workbench/client";
import type { Preset } from "../workbench/types";
import {
  alignSteps,
  isGoalTask,
  isPhysicalTask,
  readTraining,
  trainingErrors,
  trainingRequest,
  trainingTasks,
  trainingUrl,
  type TrainingSettings,
  type TrainingStep,
} from "./training";
import styles from "./application.module.css";
import local from "./online.module.css";

function TaskPreview({ task }: { task: Preset }) {
  const [failed, setFailed] = useState(false);
  return (
    <div className={local.preview}>
      {failed ? (
        <>
          <Bot size={44} />
          <span>{(task.config.robots as string[]).join(" + ")}</span>
        </>
      ) : (
        <img
          src={`/api/workbench/previews/${encodeURIComponent(task.id)}`}
          alt={`${task.name} saved scene preview`}
          onError={() => setFailed(true)}
        />
      )}
      <small>Scene preview</small>
    </div>
  );
}

export default function TrainingSetup({
  presets,
  search,
  navigate,
}: {
  presets: Preset[];
  search: string;
  navigate: (url: string, replace?: boolean) => void;
}) {
  const { settings: s, step } = readTraining(search);
  const tasks = trainingTasks(presets),
    selected = tasks.find((p) => p.id === s.preset);
  const [filter, setFilter] = useState("");
  const [showErrors, setShowErrors] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const filtered = tasks.filter((t) =>
    [
      t.name,
      t.config.instruction,
      t.config.task,
      ...(t.config.robots as string[]),
    ]
      .join(" ")
      .toLowerCase()
      .includes(filter.toLowerCase().trim()),
  );
  const options =
    selected && !filtered.includes(selected)
      ? [selected, ...filtered]
      : filtered;
  const update = (change: Partial<TrainingSettings>) => {
    setError("");
    navigate(trainingUrl({ ...s, ...change }, step), true);
  };
  const move = (next: TrainingStep) => {
    setError("");
    if (next === "review" && trainingErrors(s, selected).length) {
      setShowErrors(true);
      return;
    }
    setShowErrors(false);
    navigate(trainingUrl(s, next));
  };
  const errors = trainingErrors(s, selected);
  const start = async () => {
    if (!selected || errors.length) {
      setShowErrors(true);
      return;
    }
    setBusy(true);
    setError("");
    try {
      const run = await api<{ id: string }>(
        "/online-training",
        trainingRequest(s, selected),
      );
      location.assign(`/train/?run=${run.id}`);
    } catch (e) {
      setError((e as Error).message);
      setBusy(false);
    }
  };
  const budget = (plan: string) => {
    const steps = plan === "learn" ? 250000 : plan === "check" ? 1024 : s.steps;
    update({
      plan,
      steps: alignSteps(steps, s.workers),
      evaluations: plan === "learn" ? 5 : plan === "check" ? 1 : s.evaluations,
    });
  };
  const experimental = selected?.id === "kinova-groceries";
  return (
    <>
      <section className={styles.intro}>
        <span className={styles.eyebrow}>NEW TRAINING EXPERIMENT</span>
        <h1>What should your robot practise?</h1>
        <p>
          Choose a task, set a practice budget, then follow one experiment from
          its first attempt to evaluation.
        </p>
      </section>
      <ol className={local.steps} aria-label="Training setup steps">
        {(
          [
            ["task", "Choose a task"],
            ["plan", "Choose a plan"],
            ["review", "Review & start"],
          ] as const
        ).map(([id, label], index) => (
          <li key={id}>
            <button
              type="button"
              aria-current={step === id ? "step" : undefined}
              disabled={busy || (id !== "task" && !selected)}
              onClick={() => move(id)}
            >
              <span>{index + 1}</span>
              {label}
            </button>
          </li>
        ))}
      </ol>
      <form
        className={local.experiment}
        onSubmit={(e) => {
          e.preventDefault();
          if (step === "review") void start();
          else move(step === "task" ? "plan" : "review");
        }}
      >
        {step === "task" && (
          <section aria-label="Choose a training task">
            <h2>1. Choose the robot and task</h2>
            <p>
              The robot and its controls stay paired with the task. Nothing runs
              until you review and start.
            </p>
            <div className={local.form}>
              <label>
                Find a task
                <input
                  type="search"
                  aria-label="Search training tasks"
                  placeholder="Search a robot or task"
                  value={filter}
                  onChange={(e) => setFilter(e.target.value)}
                />
              </label>
              <label>
                Robot and task
                <select
                  aria-label="Online training task"
                  value={s.preset}
                  onChange={(e) =>
                    update({ preset: e.target.value, her: false })
                  }
                  required
                >
                  <option value="">Choose a robot and task…</option>
                  {s.preset && !selected && (
                    <option value={s.preset}>
                      Unavailable task: {s.preset}
                    </option>
                  )}
                  {options.map((t) => (
                    <option key={t.id} value={t.id}>
                      {t.name}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            {!filtered.length && (
              <p>No tasks match this search. Try another robot or task name.</p>
            )}
            {!s.preset && (
              <div className={local.empty}>
                <Bot size={32} />
                <p>Select a task to see what the robot will practise.</p>
              </div>
            )}
            {s.preset && !selected && (
              <p role="alert">
                This task is unavailable for browser training. Choose another
                task.
              </p>
            )}
            {selected && (
              <article className={local.task}>
                <TaskPreview key={selected.id} task={selected} />
                <div>
                  <span className={styles.tag}>
                    Learn in simulation · no demonstration dataset required
                  </span>
                  <h3>{selected.name}</h3>
                  <p className={local.goal}>
                    {String(selected.config.instruction)}
                  </p>
                  <p>
                    Attempts are evaluated with this environment’s original task
                    success test.
                  </p>
                  <dl className={local.facts}>
                    <dt>Starting policy</dt>
                    <dd>New, untrained policy</dd>
                    <dt>Learning feedback</dt>
                    <dd>Simulator rewards and task outcomes</dd>
                    <dt>What the policy sees</dt>
                    <dd>Robot and object state from the simulator</dd>
                  </dl>
                  {experimental ? (
                    <p className={local.notice}>
                      Experimental learning task: our previous grocery-sorting
                      pilot did not solve the task.{" "}
                      <a
                        href="https://github.com/RoboGoGoGo/RoboPolicy/blob/main/docs/physics-learning.md#retained-4000-interaction-pilot"
                        target="_blank"
                        rel="noreferrer"
                      >
                        See the results
                      </a>
                      .
                    </p>
                  ) : (
                    <p>
                      Training support means the learner can run here;
                      successful task learning still needs evaluation.
                    </p>
                  )}
                </div>
              </article>
            )}
            <div className={local.actions}>
              <button
                className={styles.primary}
                type="button"
                disabled={!selected}
                onClick={() => move("plan")}
              >
                Continue to training plan
              </button>
            </div>
          </section>
        )}
        {step === "plan" && (
          <section aria-label="Choose a training plan">
            <h2>2. How much practice?</h2>
            <p>
              {selected?.name}. Start with a setup check, or give the robot a
              longer practice budget.
            </p>
            <div className={local.plans}>
              <label className={local.plan}>
                <input
                  type="radio"
                  name="plan"
                  value="check"
                  checked={s.plan === "check"}
                  onChange={() => budget("check")}
                />
                <span>
                  <strong>Check the setup</strong>
                  <span>1,024 practice actions · 1 evaluation attempt</span>
                  <small>
                    Check that simulation, learning and saving work. This is too
                    short to establish a useful skill.
                  </small>
                </span>
              </label>
              <label className={local.plan}>
                <input
                  type="radio"
                  name="plan"
                  value="learn"
                  checked={s.plan === "learn"}
                  onChange={() => budget("learn")}
                />
                <span>
                  <strong>Run a learning experiment</strong>
                  <span>250,000 practice actions · 5 evaluation attempts</span>
                  <small>
                    Give the policy more experience. You can stop and continue
                    later; task success is not guaranteed.
                  </small>
                </span>
              </label>
              <label className={local.plan}>
                <input
                  type="radio"
                  name="plan"
                  value="custom"
                  checked={s.plan === "custom"}
                  onChange={() => budget("custom")}
                />
                <span>
                  <strong>Choose my own budget</strong>
                  <span>Set the amount of practice below.</span>
                </span>
              </label>
            </div>
            {s.plan === "custom" && (
              <label className={local.budget}>
                Practice actions
                <input
                  aria-label="Interaction budget"
                  type="number"
                  min="1001"
                  max="100000000"
                  step={s.workers}
                  value={Number.isFinite(s.steps) ? s.steps : ""}
                  onChange={(e) => update({ steps: Number(e.target.value) })}
                />
              </label>
            )}
            <div className={local.summary}>
              <h3>How this experiment works</h3>
              <p>
                A new policy tries actions in the selected simulator and learns
                from its rewards. The policy is tested before and after practice
                on {s.evaluations} separate{" "}
                {s.evaluations === 1 ? "attempt" : "attempts"}.
              </p>
              <p>
                Runs on your computer’s CPU using {s.workers} simulation{" "}
                {s.workers === 1 ? "worker" : "workers"}. First use installs a
                separate runtime. Duration depends on your machine and task.
              </p>
              <p>
                You get a saved checkpoint, evaluation results and a policy you
                can watch in Simulate.
              </p>
            </div>
            <details
              className={local.advanced}
              open={showErrors || s.plan === "custom"}
            >
              <summary>Advanced settings</summary>
              <p>
                Defaults are supplied for this setup. Change these when you want
                to control the experiment.
              </p>
              <div className={local.form}>
                <label>
                  Learning method
                  <select
                    aria-label="Learning algorithm"
                    value={s.algorithm}
                    onChange={(e) =>
                      update({
                        algorithm: e.target.value,
                        her: false,
                        workers: e.target.value === "tdmpc2" ? 1 : s.workers,
                      })
                    }
                  >
                    <option value="sac">Standard policy learning (SAC)</option>
                    <option value="tdmpc2">
                      Learn dynamics and plan (TD-MPC2)
                    </option>
                  </select>
                  <small>
                    TD-MPC2 supports robosuite tasks with one CPU worker.
                  </small>
                </label>
                {s.plan !== "custom" && (
                  <label>
                    Practice actions
                    <input
                      aria-label="Interaction budget"
                      type="number"
                      min="1001"
                      max="100000000"
                      step={s.workers}
                      value={Number.isFinite(s.steps) ? s.steps : ""}
                      onChange={(e) =>
                        update({
                          plan: "custom",
                          steps: Number(e.target.value),
                        })
                      }
                    />
                  </label>
                )}
                <label>
                  Parallel simulations
                  <input
                    aria-label="Simulation workers"
                    type="number"
                    min="1"
                    max={s.algorithm === "tdmpc2" ? 1 : 16}
                    readOnly={s.algorithm === "tdmpc2"}
                    value={Number.isFinite(s.workers) ? s.workers : ""}
                    onChange={(e) => {
                      const workers = Math.max(
                        1,
                        Math.min(16, Number(e.target.value) || 1),
                      );
                      update({ workers, steps: alignSteps(s.steps, workers) });
                    }}
                  />
                </label>
                <label>
                  Random seed
                  <input
                    aria-label="Online training seed"
                    type="number"
                    min="0"
                    max="99980"
                    value={Number.isFinite(s.seed) ? s.seed : ""}
                    onChange={(e) => update({ seed: Number(e.target.value) })}
                  />
                </label>
                <label>
                  Evaluation attempts
                  <input
                    aria-label="Evaluation episodes"
                    type="number"
                    min="1"
                    max="100"
                    value={Number.isFinite(s.evaluations) ? s.evaluations : ""}
                    onChange={(e) =>
                      update({ evaluations: Number(e.target.value) })
                    }
                  />
                </label>
              </div>
              <div className={local.checks}>
                {selected?.config.backend === "robosuite" && (
                  <label>
                    <input
                      type="checkbox"
                      checked={s.dense}
                      onChange={(e) => update({ dense: e.target.checked })}
                    />
                    Use the simulator’s progress rewards
                  </label>
                )}
                {isPhysicalTask(selected) && (
                  <>
                    <label>
                      <input
                        aria-label="Use physical observations"
                        type="checkbox"
                        checked={s.physical}
                        onChange={(e) => update({ physical: e.target.checked })}
                      />
                      Include contact, velocity and grasp observations
                    </label>
                    <label>
                      <input
                        aria-label="Vary physical parameters"
                        type="checkbox"
                        checked={s.variation}
                        onChange={(e) =>
                          update({ variation: e.target.checked })
                        }
                      />
                      Vary object mass and friction during practice
                    </label>
                  </>
                )}
                {isGoalTask(selected) && s.algorithm === "sac" && (
                  <label>
                    <input
                      aria-label="Use hindsight goal replay"
                      type="checkbox"
                      checked={s.her}
                      onChange={(e) => update({ her: e.target.checked })}
                    />
                    Reuse achieved goals for learning (HER)
                  </label>
                )}
              </div>
              <p>
                These policies use simulator state, not camera images. Rewards
                guide practice; the original task success test determines the
                reported outcome.
              </p>
            </details>
            <div className={local.actions}>
              <button
                type="button"
                className={styles.secondaryButton}
                onClick={() => move("task")}
              >
                Back to task
              </button>
              <button
                type="button"
                className={styles.primary}
                onClick={() => move("review")}
              >
                Review experiment
              </button>
            </div>
          </section>
        )}
        {step === "review" && (
          <section aria-label="Review training experiment">
            <h2>3. Review your experiment</h2>
            <p className={local.goal}>
              {selected
                ? String(selected.config.instruction)
                : "Choose a task before starting."}
            </p>
            <dl className={local.facts}>
              <dt>Robot and task</dt>
              <dd>{selected?.name ?? "No task selected"}</dd>
              <dt>Starting policy</dt>
              <dd>New, untrained policy</dd>
              <dt>Purpose</dt>
              <dd>
                {s.plan === "check"
                  ? "Check setup and saving"
                  : s.plan === "learn"
                    ? "Learning experiment"
                    : "Custom practice budget"}
              </dd>
              <dt>Practice budget</dt>
              <dd>{s.steps.toLocaleString()} simulator actions</dd>
              <dt>Evaluation</dt>
              <dd>
                {s.evaluations}{" "}
                {s.evaluations === 1 ? "test attempt" : "test attempts"} before
                and after practice
              </dd>
              <dt>Compute</dt>
              <dd>
                Your computer · CPU · {s.workers}{" "}
                {s.workers === 1 ? "worker" : "workers"}
              </dd>
              <dt>Learning method</dt>
              <dd>
                {s.algorithm === "tdmpc2"
                  ? "TD-MPC2 · dynamics and planning"
                  : "SAC · policy learning"}
              </dd>
            </dl>
            {isPhysicalTask(selected) && (
              <p>
                Physical observations: {s.physical ? "included" : "off"}. Object
                mass and friction:{" "}
                {s.variation ? "varied during practice" : "nominal conditions"}.
              </p>
            )}
            <p>
              You will get checkpoints, independent task evaluations and an
              exportable policy. Nothing starts until you press Start training.
            </p>
            {s.steps <= 4096 && (
              <p className={local.notice}>
                This short budget checks the training path. It does not
                establish that the robot has learned the task.
              </p>
            )}
            <details>
              <summary>Exact experiment settings</summary>
              <pre className={local.log}>
                {selected && !errors.length
                  ? JSON.stringify(trainingRequest(s, selected), null, 2)
                  : "Fix the settings before starting."}
              </pre>
            </details>
            <div className={local.actions}>
              <button
                className={styles.secondaryButton}
                type="button"
                disabled={busy}
                onClick={() => move("plan")}
              >
                Edit plan
              </button>
              <button
                className={styles.primary}
                type="submit"
                disabled={busy || errors.length > 0}
              >
                {busy ? "Starting experiment…" : "Start training"}
              </button>
            </div>
          </section>
        )}
        {(showErrors || step === "review") && errors.length > 0 && (
          <div role="alert" className={local.notice}>
            <ul>
              {errors.map((e) => (
                <li key={e}>{e}</li>
              ))}
            </ul>
          </div>
        )}
        {error && (
          <p role="alert">
            {error} Your settings are still here; retry when ready.
          </p>
        )}
      </form>
      <section className={local.footer}>
        <a href="/runs/">Continue an existing experiment</a>
        <details>
          <summary>
            Looking for dataset training or pretrained adaptation?
          </summary>
          <p>
            This browser flow learns through simulator interaction. RoboPolicy
            also provides dataset training and pretrained adaptation through its
            native commands.
          </p>
          <a
            href="https://github.com/RoboGoGoGo/RoboPolicy/blob/main/docs/training-base.md"
            target="_blank"
            rel="noreferrer"
          >
            Open the RoboPolicy training guide
          </a>
        </details>
      </section>
    </>
  );
}
