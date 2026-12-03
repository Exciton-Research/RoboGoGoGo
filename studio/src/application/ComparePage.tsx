"use client";

import { useEffect, useState } from "react";
import { api } from "../workbench/client";
import { useResource } from "./useResource";
import type { Job } from "../workbench/types";
import styles from "./application.module.css";
import local from "./catalog.module.css";
import EvaluationPanel from "./EvaluationPanel";
import ResearchChart from "./ResearchChart";
import SourceBadge from "./SourceBadge";
import { graphOrigin, statusLabel } from "./provenance";
import { downloadText } from "./researchMetrics";

type Result = {
  url: string;
  result: {
    matched_conditions: boolean;
    notes: string[];
    runs: {
      label: string;
      evaluation_scopes?: { label: string; purpose: string }[];
      trials: number;
      errors: number;
      native_success_rate: number | null;
      mean_steps: number;
      mean_inference_seconds: number | null;
    }[];
  };
};
export default function ComparePage() {
  const {
    data,
    error: loadError,
    loading,
    refresh,
  } = useResource<Job[]>("/jobs");
  const jobs = (data ?? []).filter(
    (job) =>
      !["queued", "running"].includes(job.status) &&
      graphOrigin(job.graph) === "workspace",
  );
  const [selected, setSelected] = useState<string[]>([]),
    [error, setError] = useState(""),
    [busy, setBusy] = useState(false),
    [result, setResult] = useState<Result | null>(null);
  useEffect(() => {
    setResult(null);
    if (data)
      setSelected((previous) =>
        previous.filter((id) =>
          data.some(
            (job) =>
              job.id === id && !["queued", "running"].includes(job.status),
          ),
        ),
      );
  }, [data]);
  const compare = async () => {
    setBusy(true);
    setError("");
    setResult(null);
    try {
      setResult(await api<Result>("/comparisons", { jobs: selected }));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <main className={styles.page}>
      <section className={styles.intro}>
        <span className={styles.eyebrow}>EXPERIMENTS</span>
        <SourceBadge origin="workspace">
          Your workspace · fresh evaluations
        </SourceBadge>
        <h1>Compare policy runs.</h1>
        <p>
          Select two to eight fresh simulation runs. The report checks task,
          goal, seed coverage and step budgets, and keeps errors and unknown
          outcomes visible. Native task success is separate from arbitrary goal
          completion.
        </p>
        <a className={styles.secondaryButton} href="/runs/">
          Back to Runs
        </a>
      </section>
      <EvaluationPanel jobs={data ?? []} />
      {loading && <p role="status">Loading simulation runs…</p>}
      {loadError && <p role="alert">{loadError}</p>}
      <button
        className={styles.secondaryButton}
        disabled={loading || busy}
        onClick={() => void refresh().catch(() => {})}
      >
        {loadError ? "Retry loading runs" : "Refresh runs"}
      </button>
      {!loading && !loadError && jobs.length === 0 ? (
        <p>
          No fresh simulation runs yet. Recorded demo replays and mixed-source
          workflows are excluded from fresh comparisons.
        </p>
      ) : (
        <div className={local.runList}>
          {jobs.map((job) => (
            <label key={job.id}>
              <input
                type="checkbox"
                checked={selected.includes(job.id)}
                disabled={
                  busy || (!selected.includes(job.id) && selected.length >= 8)
                }
                onChange={(e) => {
                  setResult(null);
                  setSelected((previous) =>
                    e.target.checked
                      ? [...previous, job.id]
                      : previous.filter((id) => id !== job.id),
                  );
                }}
              />
              <span>
                <strong>{job.name}</strong>
                <small>
                  {job.graph.nodes.some(
                    (node) =>
                      node.type === "policy" &&
                      ["motion", "random", "zero"].includes(
                        String(node.parameters.kind),
                      ),
                  )
                    ? "Baseline check · ignores language goals"
                    : "Configured policy run"}
                </small>
                <small>
                  {job.id.slice(0, 8)} · {statusLabel(job.status)} ·{" "}
                  {new Date(job.created_at * 1000).toLocaleString()}
                </small>
              </span>
            </label>
          ))}
        </div>
      )}
      <button
        className={styles.primary}
        disabled={loading || busy || selected.length < 2}
        onClick={() => void compare()}
      >
        {busy ? "Comparing…" : `Compare ${selected.length} runs`}
      </button>
      {error && <p role="alert">{error}</p>}
      {result && (
        <section className={styles.section}>
          <h2>
            {result.result.matched_conditions
              ? "Matched experimental conditions"
              : "Conditions differ"}
          </h2>
          <ResearchChart
            title="Native task success by run"
            kind="bar"
            identity={`comparison-${selected.map((id) => id.slice(0, 8)).join("-")}`}
            points={result.result.runs.map((run, x) => ({
              x,
              y:
                run.native_success_rate === null
                  ? null
                  : run.native_success_rate * 100,
            }))}
            labels={result.result.runs.map((run) => run.label)}
            xTitle="Simulation run"
            yTitle="Successful trials (%)"
            percent
          />
          <p>
            Unknown outcomes have no bar. Trial counts, errors and inference
            latency remain in the table.{" "}
            {result.result.matched_conditions
              ? "Conditions match; inspect the retained per-trial evidence before drawing conclusions."
              : "These runs use different conditions; their rates are descriptive, not a matched improvement test."}
          </p>
          <div className={local.tableWrap}>
            <table>
              <thead>
                <tr>
                  <th>Policy stack</th>
                  <th>Trials</th>
                  <th>Native success</th>
                  <th>Errors</th>
                  <th>Mean policy request</th>
                  <th>Mean steps</th>
                </tr>
              </thead>
              <tbody>
                {result.result.runs.map((run, index) => (
                  <tr key={index}>
                    <td>
                      {run.label}
                      {run.evaluation_scopes && (
                        <small className={local.scope}>
                          {[
                            ...new Set(
                              run.evaluation_scopes.map((scope) => scope.label),
                            ),
                          ].join("; ")}
                        </small>
                      )}
                    </td>
                    <td>{run.trials}</td>
                    <td>
                      {run.native_success_rate === null
                        ? "Unknown"
                        : `${(run.native_success_rate * 100).toFixed(1)}%`}
                    </td>
                    <td>{run.errors}</td>
                    <td>
                      {run.mean_inference_seconds === null
                        ? "Not recorded"
                        : `${(run.mean_inference_seconds * 1000).toFixed(1)} ms`}
                    </td>
                    <td>{run.mean_steps.toFixed(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <ul>
            {result.result.notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
          <button
            className={styles.secondaryButton}
            onClick={() =>
              downloadText(
                JSON.stringify(result.result, null, 2),
                "simulation-comparison.json",
              )
            }
          >
            Download comparison JSON
          </button>{" "}
          <a
            href={result.url}
            target="_blank"
            rel="noreferrer"
            className={styles.secondaryButton}
          >
            Open complete report
          </a>
        </section>
      )}
    </main>
  );
}
