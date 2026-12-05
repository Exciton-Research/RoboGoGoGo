"use client";

import { useEffect, useState } from "react";
import { api } from "../workbench/client";
import type { Job, Recording } from "../workbench/types";
import { useResource } from "./useResource";
import styles from "./application.module.css";
import SourceBadge from "./SourceBadge";
import local from "./catalog.module.css";
import { graphOrigin, selectionOrigin } from "./provenance";

type EpisodeChoice = { job: string; path: string; note: string; label: string };
type Selection = {
  id: string;
  name: string;
  created_at: number;
  contract: unknown;
  episodes: {
    job: string;
    path: string;
    note: string;
    seed: number;
    steps: number;
    success: boolean | null;
    instruction: string;
  }[];
};
type ImportedDataset = {
  id: string;
  name: string;
  created_at: number;
  training_command: string;
  inspection: {
    episodes: number;
    goalbc_ready: boolean;
    training_note: string;
    state_dimensions: number;
    action_dimensions: number;
    camera_shapes: Record<string, number[]>;
    splits: Record<
      string,
      { episodes: number; successful: number; steps: number }
    >;
  };
};
const active = (job: Job) => ["queued", "running"].includes(job.status);
function download(value: unknown, name: string) {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(value, null, 2)], { type: "application/json" }),
  );
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
export default function DatasetsPage() {
  const runs = useResource<Job[]>("/jobs");
  const selections = useResource<Selection[]>("/selections");
  const imported = useResource<ImportedDataset[]>("/datasets");
  const [upload, setUpload] = useState<File | null>(null);
  const [importing, setImporting] = useState(false);
  const [importError, setImportError] = useState("");
  const importData = async () => {
    if (!upload) return;
    setImporting(true);
    setImportError("");
    try {
      if (upload.size > 2_000_000_000)
        throw new Error("Choose a dataset ZIP smaller than 2 GB.");
      const response = await fetch("/api/workbench/datasets/import", {
        method: "POST",
        headers: { "Content-Type": "application/zip" },
        body: upload,
      });
      const value = await response.json();
      if (!response.ok)
        throw new Error(value.detail || "Could not import dataset");
      await imported.refresh();
      history.replaceState(
        null,
        "",
        `/datasets/?dataset=${encodeURIComponent(value.id)}`,
      );
    } catch (e) {
      setImportError((e as Error).message);
    } finally {
      setImporting(false);
    }
  };
  const [run, setRun] = useState("");
  useEffect(() => {
    setRun(new URLSearchParams(location.search).get("run") ?? "");
  }, []);
  const [recordings, setRecordings] = useState<Recording[]>([]);
  const [choices, setChoices] = useState<EpisodeChoice[]>([]);
  const [name, setName] = useState("Curated robot episodes");
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [job, setJob] = useState<Job | null>(null);
  const selectedRun =
    run ||
    runs.data?.find((j) =>
      Object.values(j.nodes).some((n) =>
        n.artifacts.some((a) => a.kind === "episode"),
      ),
    )?.id ||
    "";
  useEffect(() => {
    if (!selectedRun) return;
    let live = true;
    setLoading(true);
    setRecordings([]);
    api<Recording[]>(`/jobs/${selectedRun}/recordings`)
      .then((data) => {
        if (live) setRecordings(data);
      })
      .catch((e) => {
        if (live) setError(e.message);
      })
      .finally(() => {
        if (live) setLoading(false);
      });
    return () => {
      live = false;
    };
  }, [selectedRun]);
  useEffect(() => {
    if (!job || !active(job)) return;
    let live = true;
    const timer = setTimeout(() => {
      api<Job>(`/jobs/${job.id}`)
        .then((data) => {
          if (live) setJob(data);
        })
        .catch((e) => {
          if (live) setError(e.message);
        });
    }, 1500);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [job]);
  const save = async () => {
    setBusy(true);
    setError("");
    try {
      await api<Selection>("/selections", {
        name,
        episodes: choices.map(({ job, path, note }) => ({ job, path, note })),
      });
      setChoices([]);
      await selections.refresh();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const exportData = async (id: string) => {
    setBusy(true);
    setError("");
    try {
      setJob(await api<Job>(`/selections/${id}/export`, { videos: false }));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <main className={styles.page}>
      <section className={styles.intro}>
        <span className={styles.eyebrow}>DATASETS</span>
        <h1>Turn useful episodes into the next policy test.</h1>
        <p>
          Select recordings across runs, add quality notes and export an aligned
          local LeRobot dataset. Success, failure and unknown outcomes remain
          visible. Train using your preferred tools, then import the updated
          checkpoint with the same contract and compare fresh runs.
        </p>
      </section>
      {(error || runs.error || selections.error) && (
        <p role="alert">{error || runs.error || selections.error}</p>
      )}
      <section className={local.form}>
        <h2>Import generated experience</h2>
        <p>
          In RoboScenario, choose “Export dataset ZIP”, then select it here.
          Recordings, camera streams, outcomes and training splits are verified
          and copied into your workspace.
        </p>
        <label>
          Dataset ZIP
          <input
            aria-label="Dataset ZIP"
            type="file"
            accept=".zip,application/zip"
            disabled={importing}
            onChange={(e) => setUpload(e.target.files?.[0] ?? null)}
          />
        </label>
        <button
          className={styles.primary}
          type="button"
          disabled={!upload || importing}
          onClick={importData}
        >
          {importing ? "Importing and verifying recordings…" : "Import dataset"}
        </button>
        {(importError || imported.error) && (
          <p role="alert">{importError || imported.error}</p>
        )}
        <p role="status">
          {imported.loading
            ? "Loading imported datasets…"
            : `${imported.data?.length ?? 0} imported dataset${imported.data?.length === 1 ? "" : "s"} in your workspace`}
        </p>
        {imported.data?.map((item) => (
          <article key={item.id} id={`dataset-${item.id}`}>
            <SourceBadge origin="workspace" />
            <h3>{item.name}</h3>
            <p>
              Imported {new Date(item.created_at * 1000).toLocaleString()} ·{" "}
              {item.inspection.episodes} verified episodes ·{" "}
              {item.inspection.state_dimensions} state /{" "}
              {item.inspection.action_dimensions} action dimensions ·{" "}
              {Object.keys(item.inspection.camera_shapes).length} camera
              {Object.keys(item.inspection.camera_shapes).length === 1
                ? ""
                : "s"}
            </p>
            <p>
              {Object.entries(item.inspection.splits)
                .map(
                  ([split, value]) =>
                    `${split}: ${value.successful}/${value.episodes} successful, ${value.steps} transitions`,
                )
                .join(" · ")}
            </p>
            <p>{item.inspection.training_note}</p>
            <a
              className={styles.secondaryButton}
              href={`/api/workbench/datasets/${item.id}/report`}
              target="_blank"
              rel="noopener"
            >
              Inspect imported recordings
            </a>
            {item.inspection.goalbc_ready && (
              <details>
                <summary>Train a GoalBC baseline with RoboPolicy</summary>
                <p>
                  Run this command in a Python environment with RoboPolicy
                  installed. This trains a small RGB/state baseline; task
                  performance needs a separate native evaluation.
                </p>
                <pre>{item.training_command}</pre>
              </details>
            )}
          </article>
        ))}
      </section>
      <section className={local.form}>
        <h2>Curate recordings</h2>
        <p>
          Your simulation recordings and bundled examples are labeled
          separately. A selected example keeps its original source and outcomes
          when exported.
        </p>
        {selectedRun && (
          <SourceBadge
            origin={graphOrigin(
              runs.data?.find((j) => j.id === selectedRun)?.graph,
            )}
          />
        )}
        <label>
          Source run
          <select
            aria-label="Source run"
            value={selectedRun}
            onChange={(e) => {
              setRun(e.target.value);
              history.replaceState(
                null,
                "",
                `/datasets/?run=${encodeURIComponent(e.target.value)}`,
              );
            }}
          >
            <option value="" disabled>
              Choose a run with recordings
            </option>
            {runs.data?.map((j) => (
              <option value={j.id} key={j.id}>
                {graphOrigin(j.graph) === "example"
                  ? "[Bundled example]"
                  : graphOrigin(j.graph) === "workspace"
                    ? "[Your workspace]"
                    : "[Check source]"}{" "}
                {j.name} · {j.id.slice(0, 8)} · {j.status}
              </option>
            ))}
          </select>
        </label>
        {loading ? (
          <p role="status">Loading recordings…</p>
        ) : recordings.length ? (
          <div className={local.runList}>
            {recordings.map((r) => {
              const chosen = choices.some(
                (c) => c.job === selectedRun && c.path === r.path,
              );
              return (
                <label key={r.path}>
                  <input
                    type="checkbox"
                    checked={chosen}
                    onChange={(e) =>
                      setChoices((current) =>
                        e.target.checked
                          ? [
                              ...current,
                              {
                                job: selectedRun,
                                path: r.path,
                                note: "",
                                label: `${r.task} · seed ${r.seed}`,
                              },
                            ]
                          : current.filter(
                              (c) =>
                                !(c.job === selectedRun && c.path === r.path),
                            ),
                      )
                    }
                  />
                  <span>
                    <strong>
                      {r.task} · seed {r.seed} · {r.steps} steps
                    </strong>
                    <small>
                      {r.success === null
                        ? "Native outcome unknown"
                        : r.success
                          ? "Native task reached"
                          : "Native task not reached"}{" "}
                      · {r.instruction || "Instruction not recorded"}
                    </small>
                  </span>
                </label>
              );
            })}
          </div>
        ) : (
          <p>
            No recorded episodes in this run. Run a simulation or open a
            recorded example first.
          </p>
        )}
        <h3>Selected episodes ({choices.length})</h3>
        {choices.map((c) => (
          <label key={`${c.job}/${c.path}`}>
            {c.label}
            <input
              aria-label={`Quality note for ${c.label}`}
              value={c.note}
              placeholder="Quality note or reason to include"
              maxLength={1000}
              onChange={(e) =>
                setChoices((current) =>
                  current.map((v) =>
                    v === c ? { ...v, note: e.target.value } : v,
                  ),
                )
              }
            />
            <button
              className={styles.secondaryButton}
              onClick={() =>
                setChoices((current) => current.filter((v) => v !== c))
              }
            >
              Remove episode
            </button>
          </label>
        ))}
        <label>
          Selection name
          <input
            value={name}
            maxLength={120}
            onChange={(e) => setName(e.target.value)}
          />
        </label>
        <button
          className={styles.primary}
          disabled={busy || !choices.length || !name.trim()}
          onClick={() => void save()}
        >
          Save immutable selection
        </button>
        <p>
          Each selection pins the source archive hashes. Export requires
          identical robot, state, action, cameras and control rate; tasks may
          differ.
        </p>
      </section>
      {job && (
        <section className={local.form} aria-live="polite">
          <SourceBadge origin="workspace">
            Your workspace · export job
          </SourceBadge>
          <h2>Dataset export · {job.status}</h2>
          {Object.entries(job.nodes).map(([id, node]) => (
            <p key={id}>
              {node.message || id} · {node.status}
            </p>
          ))}
          {job.error && <p role="alert">{job.error}</p>}
          <a href={`/workbench/?job=${job.id}`}>
            Open export progress and logs
          </a>
          {Object.values(job.nodes)
            .flatMap((n) => n.artifacts)
            .map((a) => (
              <p key={a.path}>
                <a href={a.url}>{a.label}</a>
              </p>
            ))}
        </section>
      )}
      <section className={styles.section}>
        <h2>Saved selections</h2>
        {selections.loading && <p role="status">Loading selections…</p>}
        {!selections.loading && !selections.data?.length && (
          <p>No saved selections yet.</p>
        )}
        {selections.data?.map((s) => (
          <article className={local.form} key={s.id}>
            <SourceBadge
              origin={selectionOrigin(
                s.episodes.map((e) =>
                  graphOrigin(runs.data?.find((j) => j.id === e.job)?.graph),
                ),
              )}
            />
            <h3>{s.name}</h3>
            <p>
              Selection saved in your workspace. Episode labels describe the
              original data source.
            </p>
            <p>
              {s.episodes.length} episodes ·{" "}
              {s.episodes.reduce((n, e) => n + e.steps, 0)} transitions
            </p>
            <details>
              <summary>Episode provenance and quality notes</summary>
              {s.episodes.map((e) => (
                <p key={`${e.job}/${e.path}`}>
                  <SourceBadge
                    origin={graphOrigin(
                      runs.data?.find((j) => j.id === e.job)?.graph,
                    )}
                  />{" "}
                  <a href={`/simulate/?job=${e.job}`}>
                    Source run {e.job.slice(0, 8)}
                  </a>{" "}
                  · {e.instruction} · seed {e.seed} ·{" "}
                  {e.success === null
                    ? "unknown outcome"
                    : e.success
                      ? "native task reached"
                      : "native task not reached"}
                  {e.note ? ` · ${e.note}` : ""}
                </p>
              ))}
            </details>
            <div className={styles.actions}>
              <button
                className={styles.primary}
                disabled={busy}
                onClick={() => void exportData(s.id)}
              >
                Export local LeRobot dataset
              </button>
              <button
                className={styles.secondaryButton}
                onClick={() => download(s, "selection.json")}
              >
                Download selection
              </button>
              <button
                className={styles.secondaryButton}
                onClick={() => download(s.contract, "robogogogo.json")}
              >
                Download training contract
              </button>
              <a
                className={styles.secondaryButton}
                href={`/models/?selection=${s.id}#import-policy`}
              >
                Test updated checkpoint
              </a>
            </div>
          </article>
        ))}
      </section>
    </main>
  );
}
