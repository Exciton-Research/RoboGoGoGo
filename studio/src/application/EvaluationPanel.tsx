"use client";

import { useEffect, useRef, useState } from "react";
import { api } from "../workbench/client";
import type { Catalog, Graph, Parameters, Job } from "../workbench/types";
import { useResource } from "./useResource";
import styles from "./application.module.css";
import local from "./catalog.module.css";

type Specification = {
  schema: string;
  name: string;
  seeds: number[];
  steps: number;
  environments: { id: string; parameters: Parameters; goal?: string }[];
  policies: { id: string; template?: string; graph?: Graph }[];
};
type Counts = {
  expected_trials: number;
  known_outcomes: number;
  native_successes: number;
  native_success_rate: number | null;
  errors: number;
};
type Evaluation = {
  id: string;
  name: string;
  status: string;
  completed_cases: number;
  expected_trials: number;
  specification: Specification;
  results: (Counts & { policy: string; workflow_errors: number })[];
  cells: {
    policy: string;
    environment: string;
    status: string;
    job?: string;
    submitted?: boolean;
    error?: string;
    diagnostic?: { category: string; hint: string };
    progress?: {
      message: string;
      phase?: string;
      step?: number;
      max_steps?: number;
      seed?: number;
    };
    trials: {
      seed: number;
      steps: number;
      success: boolean | null;
      error?: string;
      evaluation_scope?: { label: string };
      physics?: {
        max_objects_placed: number;
        stable_grasp_object_seconds: number;
        grasp_losses: number;
      };
    }[];
  }[];
};
const active = (value: Evaluation) =>
  ["queued", "running", "cancelling"].includes(value.status);

function download(value: unknown, filename: string) {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(value, null, 2)], { type: "application/json" }),
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export default function EvaluationPanel({ jobs }: { jobs: Job[] }) {
  const catalog = useResource<Catalog>("/catalog");
  const evaluations = useResource<Evaluation[]>("/evaluations");
  const input = useRef<HTMLInputElement>(null);
  const [name, setName] = useState("Policy evaluation");
  const [seeds, setSeeds] = useState("0, 1");
  const [steps, setSteps] = useState(400);
  const [environments, setEnvironments] = useState([
    "libero-spatial",
    "libero-spatial-1",
    "libero-spatial-2",
  ]);
  const [policies, setPolicies] = useState(["smolvla-libero"]);
  const [imported, setImported] = useState<Specification | null>(null);
  const [expanded, setExpanded] = useState(false);
  useEffect(() => {
    if (imported) setExpanded(true);
  }, [imported]);
  const [selected, setSelected] = useState("");
  useEffect(() => {
    const id = new URL(location.href).searchParams.get("evaluation");
    if (id) setSelected(id);
  }, []);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [validated, setValidated] = useState("");
  const [preview, setPreview] = useState<{
    expected_trials: number;
    cells: unknown[];
  } | null>(null);
  useEffect(() => {
    const identity = new URL(window.location.href).searchParams.get("retest");
    if (!identity) return;
    let live = true;
    api<Specification>(`/policies/${encodeURIComponent(identity)}/retest`)
      .then((value) => {
        if (live) setImported(value);
      })
      .catch((e) => {
        if (live) setError(e.message);
      });
    return () => {
      live = false;
    };
  }, []);
  const specification: Specification = imported ?? {
    schema: "robogogogo-evaluation-v1",
    name,
    seeds: seeds
      .split(/[,\s]+/)
      .filter(Boolean)
      .map(Number),
    steps,
    environments: environments.map((id) => ({
      id,
      parameters: { preset: id },
    })),
    policies: policies.map((id) => {
      const saved = jobs.find((job) => job.id === id);
      if (saved) return { id: `saved-${id}`, graph: saved.graph };
      const model = catalog.data?.models.find((value) => value.id === id);
      if (model)
        return { id, template: id === "openvla-libero-spatial" ? "vla" : id };
      const graph = structuredClone(
        catalog.data?.templates.find((value) => value.id === "policy")?.graph,
      );
      if (graph)
        graph.nodes.find((node) => node.type === "policy")!.parameters.kind =
          id;
      return { id, graph };
    }),
  };
  const serialized = JSON.stringify(specification);
  const values = evaluations.data ?? [];
  const current = values.find((value) => value.id === selected) ?? values[0];
  const runningCase = current?.cells.find((cell) =>
    ["queued", "running"].includes(cell.status),
  );
  useEffect(() => {
    if (!evaluations.data?.some(active)) return;
    const timer = setTimeout(
      () => void evaluations.refresh().catch(() => {}),
      2000,
    );
    return () => clearTimeout(timer);
  }, [evaluations.data, evaluations.refresh]);

  const validate = async () => {
    setBusy(true);
    setError("");
    setPreview(null);
    setValidated("");
    try {
      const value = await api<{ expected_trials: number; cells: unknown[] }>(
        "/evaluations/validate",
        specification,
      );
      setPreview(value);
      setValidated(serialized);
    } catch (error) {
      setError((error as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const start = async () => {
    setBusy(true);
    setError("");
    try {
      const value = await api<Evaluation>("/evaluations", specification);
      setSelected(value.id);
      await evaluations.refresh();
    } catch (error) {
      setError((error as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const action = async (kind: string) => {
    if (!current) return;
    setBusy(true);
    setError("");
    try {
      await api(`/evaluations/${current.id}/${kind}`, {});
      await evaluations.refresh();
    } catch (error) {
      setError((error as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <section
      id="evaluations"
      className={styles.section}
      aria-label="Evaluation suites"
    >
      <h2>Test policies across tasks and seeds</h2>
      <p>
        Choose environments and policy workflows. Every pairing uses the same
        seeds and step budget. Validation checks compatibility before any
        simulator or model starts.
      </p>
      {catalog.error && (
        <p role="alert">
          {catalog.error}{" "}
          <button onClick={() => void catalog.refresh().catch(() => {})}>
            Retry loading evaluation catalog
          </button>
        </p>
      )}
      {catalog.data && (
        <details
          className={local.suiteBuilder}
          open={expanded}
          onToggle={(event) => setExpanded(event.currentTarget.open)}
        >
          <summary>Configure evaluation</summary>
          {imported ? (
            <>
              <p>
                Imported: <strong>{imported.name}</strong>. The imported
                workflows, tasks, goals and seeds will be used.
              </p>
              <div role="region" aria-label="Imported evaluation settings">
                <dl className={local.facts}>
                  <dt>Seeds</dt>
                  <dd>{imported.seeds.join(", ")}</dd>
                  <dt>Steps per episode</dt>
                  <dd>{imported.steps}</dd>
                  <dt>Scheduled trials</dt>
                  <dd>
                    {imported.seeds.length *
                      imported.environments.length *
                      imported.policies.length}
                  </dd>
                  <dt>Environments</dt>
                  <dd>
                    {imported.environments.map((environment) => (
                      <p key={environment.id}>
                        {environment.id}:{" "}
                        {String(
                          (
                            environment.parameters.config as
                              Parameters | undefined
                          )?.task ??
                            environment.parameters.preset ??
                            "Imported configuration",
                        )}
                        {environment.goal ? ` · ${environment.goal}` : ""}
                      </p>
                    ))}
                  </dd>
                  <dt>Policies</dt>
                  <dd>
                    {imported.policies.map((policy) => {
                      const model = policy.graph?.nodes.find(
                        (node) => node.type === "model",
                      );
                      const worker = policy.graph?.nodes.find(
                        (node) => node.type === "policy",
                      );
                      const source = model
                        ? model.parameters.local_path ||
                          model.parameters.repository ||
                          model.parameters.recipe
                        : worker?.parameters.checkpoint ||
                          worker?.parameters.factory ||
                          worker?.parameters.kind ||
                          policy.template;
                      return (
                        <p key={policy.id}>
                          {policy.id}: {String(source ?? "Custom workflow")}
                          {model?.parameters.revision
                            ? ` @ ${model.parameters.revision}`
                            : ""}
                        </p>
                      );
                    })}
                  </dd>
                </dl>
              </div>
              <button
                onClick={() => {
                  setImported(null);
                  setValidated("");
                  setPreview(null);
                }}
              >
                Use form settings
              </button>
            </>
          ) : (
            <div className={local.suiteFields}>
              <label className={local.suiteName}>
                Evaluation name
                <input
                  aria-label="Evaluation name"
                  maxLength={120}
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                />
              </label>
              <label>
                Seeds
                <input
                  aria-label="Evaluation seeds"
                  value={seeds}
                  onChange={(e) => setSeeds(e.target.value)}
                />
              </label>
              <label>
                Steps per episode
                <input
                  aria-label="Evaluation steps"
                  type="number"
                  min={1}
                  max={10000}
                  value={steps}
                  onChange={(e) => setSteps(Number(e.target.value))}
                />
              </label>
              <label className={local.suiteEnvironments}>
                Environments
                <select
                  aria-label="Evaluation environments"
                  multiple
                  size={6}
                  value={environments}
                  onChange={(e) =>
                    setEnvironments(
                      [...e.target.selectedOptions].map(
                        (option) => option.value,
                      ),
                    )
                  }
                >
                  {catalog.data.presets.map((preset) => (
                    <option key={preset.id} value={preset.id}>
                      {preset.name}
                    </option>
                  ))}
                </select>
              </label>
              <fieldset className={local.suitePolicies}>
                <legend>Policies</legend>
                {[
                  ...catalog.data.models.map((model) => ({
                    id: model.id,
                    name: model.name,
                  })),
                  ...["motion", "zero", "random"].map((id) => ({
                    id,
                    name: `${id} · baseline, ignores language`,
                  })),
                ].map((policy) => (
                  <label className={local.suiteCheck} key={policy.id}>
                    <input
                      type="checkbox"
                      checked={policies.includes(policy.id)}
                      onChange={(e) =>
                        setPolicies((previous) =>
                          e.target.checked
                            ? [...previous, policy.id]
                            : previous.filter((id) => id !== policy.id),
                        )
                      }
                    />
                    {policy.name}
                  </label>
                ))}
                {jobs.some((job) =>
                  job.graph.nodes.some((node) => node.type === "rollout"),
                ) && (
                  <details>
                    <summary>Use a saved policy workflow</summary>
                    <div
                      className={local.suiteSaved}
                      role="region"
                      aria-label="Saved policy workflows"
                      tabIndex={0}
                    >
                      {jobs
                        .filter((job) =>
                          job.graph.nodes.some(
                            (node) => node.type === "rollout",
                          ),
                        )
                        .map((job) => (
                          <label className={local.suiteCheck} key={job.id}>
                            <input
                              type="checkbox"
                              checked={policies.includes(job.id)}
                              onChange={(event) =>
                                setPolicies((previous) =>
                                  event.target.checked
                                    ? [...previous, job.id]
                                    : previous.filter((id) => id !== job.id),
                                )
                              }
                            />
                            {job.name} · {job.id.slice(0, 8)}
                          </label>
                        ))}
                    </div>
                  </details>
                )}
              </fieldset>
            </div>
          )}
          <div className={local.suiteActions}>
            <button
              className={styles.secondaryButton}
              disabled={busy}
              onClick={() => void validate()}
            >
              Validate evaluation
            </button>
            <button
              className={styles.secondaryButton}
              disabled={busy}
              onClick={() => input.current?.click()}
            >
              Import evaluation JSON
            </button>
            <button
              className={styles.secondaryButton}
              onClick={() => download(specification, "evaluation.json")}
            >
              Export evaluation JSON
            </button>
            <input
              hidden
              ref={input}
              type="file"
              accept=".json,application/json"
              aria-label="Evaluation JSON file"
              onChange={async (e) => {
                const file = e.target.files?.[0];
                if (!file) return;
                try {
                  if (file.size > 1024 * 1024)
                    throw new Error("Evaluation exceeds 1 MB");
                  const value = JSON.parse(await file.text()) as Specification;
                  const plan = await api<{ specification: Specification }>(
                    "/evaluations/validate",
                    value,
                  );
                  setImported(plan.specification);
                  setError("");
                  setValidated("");
                  setPreview(null);
                } catch (error) {
                  setError((error as Error).message);
                } finally {
                  e.target.value = "";
                }
              }}
            />
          </div>
          {preview && validated === serialized && (
            <p role="status">
              Ready: {preview.cells.length} policy/environment cases,{" "}
              {preview.expected_trials} scheduled trials. Running can install
              isolated runtimes and download checkpoints.
            </p>
          )}
          <button
            className={styles.primary}
            disabled={busy || validated !== serialized || values.some(active)}
            onClick={() => void start()}
          >
            Run evaluation
          </button>
        </details>
      )}
      {error && <p role="alert">{error}</p>}
      {evaluations.error && (
        <p role="alert">
          Evaluation history could not refresh: {evaluations.error}
        </p>
      )}
      <button
        className={styles.secondaryButton}
        disabled={busy || evaluations.loading}
        onClick={() => void evaluations.refresh().catch(() => {})}
      >
        Refresh evaluations
      </button>
      {!evaluations.data && evaluations.loading && (
        <p role="status">Loading evaluations…</p>
      )}
      {values.length > 0 && (
        <label className={local.suiteSelect}>
          Saved evaluation
          <select
            aria-label="Saved evaluation"
            value={current?.id ?? ""}
            onChange={(e) => setSelected(e.target.value)}
          >
            {values.map((value) => (
              <option key={value.id} value={value.id}>
                {value.name} · {value.status} · {value.id.slice(0, 8)}
              </option>
            ))}
          </select>
        </label>
      )}
      {current && (
        <div>
          <h3>{current.name}</h3>
          <progress
            aria-label="Evaluation case progress"
            value={current.completed_cases}
            max={current.cells.length || 1}
          />
          <p role="status">
            {current.status} · {current.completed_cases}/{current.cells.length}{" "}
            cases finished · {current.expected_trials} scheduled trials
          </p>
          {active(current) && runningCase && (
            <p>
              {runningCase.policy} · {runningCase.environment}:{" "}
              {runningCase.progress?.phase === "loading_policy"
                ? "Loading policy"
                : (runningCase.progress?.message ?? runningCase.status)}
              {runningCase.progress?.seed !== undefined &&
                ` · seed ${runningCase.progress.seed}`}
              {runningCase.progress?.step !== undefined &&
                ` · step ${runningCase.progress.step}/${runningCase.progress.max_steps}`}
            </p>
          )}
          <p>
            Native task success measures each configured simulator task.
            Baselines ignore language; custom goals without an evaluator remain
            unknown. These trials do not establish a model ranking or general
            robot competence.
          </p>
          <div className={local.suiteActions}>
            {active(current) && (
              <button
                disabled={busy || current.status === "cancelling"}
                onClick={() => void action("cancel")}
              >
                {current.status === "cancelling"
                  ? "Cancelling evaluation…"
                  : "Cancel evaluation"}
              </button>
            )}
            {["cancelled", "interrupted"].includes(current.status) && (
              <button
                disabled={busy || values.some(active)}
                onClick={() => void action("resume")}
              >
                Resume unfinished cases
              </button>
            )}
            <button
              onClick={() => download(current.specification, "evaluation.json")}
            >
              Save evaluated specification
            </button>
            <button
              onClick={() => download(current, "evaluation-results.json")}
            >
              Save evaluation results
            </button>
          </div>
          <div
            className={local.tableWrap}
            tabIndex={0}
            role="region"
            aria-label="Evaluation coverage results"
          >
            <table>
              <thead>
                <tr>
                  <th>Policy</th>
                  <th>Scheduled</th>
                  <th>Known outcomes</th>
                  <th>Native success</th>
                  <th>Trial errors</th>
                  <th>Workflow errors</th>
                </tr>
              </thead>
              <tbody>
                {current.results.map((result) => (
                  <tr key={result.policy}>
                    <td>{result.policy}</td>
                    <td>{result.expected_trials}</td>
                    <td>{result.known_outcomes}</td>
                    <td>
                      {result.native_success_rate === null
                        ? "Unknown"
                        : `${result.native_successes}/${result.expected_trials} (${(result.native_success_rate * 100).toFixed(1)}%)`}
                    </td>
                    <td>{result.errors}</td>
                    <td>{result.workflow_errors}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {current.cells.map((cell) => (
            <details
              className={local.suiteCase}
              key={cell.policy + "/" + cell.environment}
            >
              <summary>
                {cell.policy} · {cell.environment} ·{" "}
                {cell.status === "failed"
                  ? "execution error"
                  : cell.status === "succeeded"
                    ? "execution completed"
                    : cell.status}
              </summary>
              {cell.job && cell.submitted !== false && (
                <a href={`/workbench/?job=${encodeURIComponent(cell.job)}`}>
                  Open case workflow, logs and recordings
                </a>
              )}
              {cell.error && <p>{cell.error}</p>}
              {cell.diagnostic && <p>{cell.diagnostic.hint}</p>}
              <div
                className={local.tableWrap}
                tabIndex={0}
                role="region"
                aria-label={`${cell.policy} ${cell.environment} trials`}
              >
                <table>
                  <thead>
                    <tr>
                      <th>Seed</th>
                      <th>Steps</th>
                      <th>Native outcome</th>
                      <th>Physical feedback</th>
                      <th>Scope or error</th>
                    </tr>
                  </thead>
                  <tbody>
                    {cell.trials.map((trial) => (
                      <tr key={trial.seed}>
                        <td>{trial.seed}</td>
                        <td>{trial.steps}</td>
                        <td>
                          {trial.error || typeof trial.success !== "boolean"
                            ? "Unknown"
                            : trial.success
                              ? "Reached"
                              : "Not reached"}
                        </td>
                        <td>
                          {trial.physics
                            ? `${trial.physics.max_objects_placed} max placed · ${trial.physics.stable_grasp_object_seconds.toFixed(2)} stable object-seconds · ${trial.physics.grasp_losses} grasp losses`
                            : "—"}
                        </td>
                        <td>
                          {trial.error ??
                            trial.evaluation_scope?.label ??
                            "Native simulator task"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          ))}
        </div>
      )}
    </section>
  );
}
