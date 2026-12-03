"use client";

import { useEffect, useState } from "react";
import { api } from "../workbench/client";
import type { Graph, Job } from "../workbench/types";
import styles from "./application.module.css";
import SourceBadge from "./SourceBadge";
import local from "./catalog.module.css";

type Release = {
  model_id: string;
  version: string;
  license: string;
  bytes: number;
  revision: string | null;
  release_sha256: string;
  supported: boolean;
  reason: string | null;
  binding: { task?: string; robots?: string[] };
  provenance: {
    language_conditioned?: boolean;
    privileged_state?: boolean;
    scope?: string;
  };
  evidence: {
    evidence_kind?: string;
    metrics?: { successes?: number; trials?: number };
  };
};
type Imported = {
  id: string;
  release: Release;
  graph: Graph | null;
  download_graph: Graph;
  downloaded?: boolean;
  local_path?: string;
};

export default function ModelReleasesPanel() {
  const [source, setSource] = useState("huggingface");
  const [checkpoint, setCheckpoint] = useState("");
  const [revision, setRevision] = useState("main");
  const [maxGb, setMaxGb] = useState("2");
  const [inspection, setInspection] = useState<Release | null>(null);
  const [selection, setSelection] = useState("");
  const [entries, setEntries] = useState<Imported[]>([]);
  const [job, setJob] = useState<Job | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const value = { source, checkpoint, revision, max_gb: Number(maxGb) };
  const key = JSON.stringify(value);
  const current = inspection && selection === key;
  const active = !!job && ["queued", "running"].includes(job.status);
  const refresh = () => api<Imported[]>("/releases").then(setEntries);
  useEffect(() => {
    void refresh().catch((e) => setError(e.message));
  }, []);
  useEffect(() => {
    if (!active || !job) return;
    const timer = setTimeout(() => {
      api<Job>(`/jobs/${job.id}`)
        .then((next) => {
          setJob(next);
          if (!["queued", "running"].includes(next.status))
            void refresh().catch((e) => setError(e.message));
        })
        .catch((e) => setError(e.message));
    }, 1500);
    return () => clearTimeout(timer);
  }, [job, active]);
  const inspect = async () => {
    setBusy(true);
    setError("");
    setInspection(null);
    try {
      setInspection(await api<Release>("/releases/inspect", value));
      setSelection(key);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const add = async () => {
    if (!current) return;
    setBusy(true);
    setError("");
    try {
      await api<Imported>("/releases/import", {
        ...value,
        revision: inspection.revision,
        release_sha256: inspection.release_sha256,
      });
      await refresh();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const download = async (entry: Imported) => {
    setBusy(true);
    setError("");
    try {
      setJob(await api<Job>("/jobs", entry.download_graph));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <section className={styles.section} id="model-releases">
      <h2>Hugging Face model releases</h2>
      <p>
        Import a published robopolicy release with its weights, data provenance
        and native simulation binding. Downloads run locally with progress logs
        and verify every file. No training environment is required to simulate a
        supported release.
      </p>
      <div className={local.form}>
        <label>
          Release source
          <select
            aria-label="Release source"
            value={source}
            onChange={(e) => setSource(e.target.value)}
          >
            <option value="huggingface">Public Hugging Face model</option>
            <option value="local">Prepared release on this server</option>
          </select>
        </label>
        <label>
          Release checkpoint
          <input
            aria-label="Release checkpoint"
            value={checkpoint}
            onChange={(e) => setCheckpoint(e.target.value)}
            placeholder={
              source === "local" ? "/path/to/model/version" : "owner/model"
            }
          />
        </label>
        {source === "huggingface" && (
          <label>
            Release revision
            <input
              aria-label="Release revision"
              value={revision}
              onChange={(e) => setRevision(e.target.value)}
            />
          </label>
        )}
        <label>
          Maximum download (GB)
          <input
            aria-label="Release download budget"
            type="number"
            min="0.001"
            max="100"
            step="0.1"
            value={maxGb}
            onChange={(e) => setMaxGb(e.target.value)}
          />
        </label>
      </div>
      <div className={styles.actions}>
        <button
          className={styles.secondaryButton}
          disabled={busy || !checkpoint.trim()}
          onClick={() => void inspect()}
        >
          {busy ? "Working…" : "Inspect release"}
        </button>
        <button
          className={styles.primary}
          disabled={busy || !current}
          onClick={() => void add()}
        >
          Add to model library
        </button>
      </div>
      {current && (
        <article className={styles.card}>
          <div className={styles.cardContent}>
            <h3>
              {inspection.model_id} · {inspection.version}
            </h3>
            <p>
              {(inspection.bytes / 1_000_000).toFixed(1)} MB ·{" "}
              {inspection.license} ·{" "}
              {inspection.supported
                ? "Native simulation available"
                : "Download and native inference only"}
            </p>
            <p>{inspection.reason ?? inspection.provenance.scope}</p>
            {inspection.supported && (
              <p>
                Environment: {inspection.binding.task} ·{" "}
                {inspection.binding.robots?.join(", ")}
              </p>
            )}
            <p>
              {inspection.provenance.language_conditioned === true
                ? "Language-conditioned"
                : inspection.provenance.language_conditioned === false
                  ? "Task policy; does not follow language instructions"
                  : "Language support undeclared"}
              {inspection.provenance.privileged_state
                ? " · Uses privileged simulator state"
                : ""}
              .
            </p>
            <p>
              Evidence: {inspection.evidence.evidence_kind ?? "unknown"}. See
              the bundled model card for its evaluation protocol and limits.
            </p>
            {inspection.evidence.evidence_kind === "simulation" &&
              inspection.evidence.metrics && (
                <p>
                  Publisher-reported native task outcomes:{" "}
                  {inspection.evidence.metrics.successes}/
                  {inspection.evidence.metrics.trials}. These are the release's
                  recorded trials, not a fresh local evaluation.
                </p>
              )}
            {inspection.revision && (
              <p>
                Hub commit: <code>{inspection.revision}</code>
              </p>
            )}
          </div>
        </article>
      )}
      {error && <p role="alert">{error}</p>}
      {job && (
        <p role="status">
          Download {job.status}
          {job.error ? `: ${job.error}` : ""}.{" "}
          <a href={`/workbench/?job=${job.id}`}>View progress and logs</a>
          {active && (
            <>
              {" "}
              ·{" "}
              <button
                className={styles.secondaryButton}
                onClick={() =>
                  void api(`/jobs/${job.id}/cancel`, {}).catch((e) =>
                    setError(e.message),
                  )
                }
              >
                Cancel download
              </button>
            </>
          )}
        </p>
      )}
      {entries.map((entry) => (
        <article className={styles.card} key={entry.id}>
          <div className={styles.cardContent}>
            <SourceBadge origin="imported" />
            <p>
              Added to your library. Training and reported evaluation belong to
              the release’s source.
            </p>
            <h3>
              {entry.release.model_id} · {entry.release.version}
            </h3>
            <p>
              {entry.downloaded ? "Downloaded locally" : "Ready to download"} ·{" "}
              {entry.release.supported
                ? "Native simulation available"
                : entry.release.reason}
            </p>
            <div className={styles.actions}>
              <button
                className={styles.secondaryButton}
                disabled={busy || active}
                onClick={() => void download(entry)}
              >
                {entry.downloaded ? "Verify cached model" : "Download model"}
              </button>
              {entry.graph && (
                <a
                  className={styles.primary}
                  href={`/workbench/?policy=${entry.id}`}
                >
                  Open simulation workflow
                </a>
              )}
            </div>
            {entry.local_path && (
              <p>
                Local release: <code>{entry.local_path}</code>
              </p>
            )}
          </div>
        </article>
      ))}
    </section>
  );
}
