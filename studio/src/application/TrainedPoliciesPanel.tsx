"use client";

import { useState } from "react";
import { api } from "../workbench/client";
import type { Job } from "../workbench/types";
import { useResource } from "./useResource";
import styles from "./application.module.css";
import SourceBadge from "./SourceBadge";
import local from "./catalog.module.css";

type TrainedPolicy = {
  id: string;
  name: string;
  task: string;
  robots: string[];
  origin: string;
  run: string;
  seed: number;
  updates: number | null;
  interaction_steps?: number | null;
  successes: number | null;
  trials: number | null;
  selected: boolean | null;
  ready: boolean;
  reason: string | null;
};

type Library = { models: TrainedPolicy[]; warnings: string[] };

export default function TrainedPoliciesPanel() {
  const {
    data,
    loading,
    error: loadError,
    refresh,
  } = useResource<Library>("/trained-policies");
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState("");
  const open = async (model: TrainedPolicy, run: boolean) => {
    setBusy(model.id);
    setError("");
    try {
      const imported = await api<{ id: string; graph: Job["graph"] }>(
        `/trained-policies/${model.id}/open`,
        {},
      );
      if (run) {
        const job = await api<Job>("/jobs", imported.graph);
        window.location.assign(`/simulate/?job=${job.id}`);
      } else {
        window.location.assign(`/workbench/?policy=${imported.id}`);
      }
    } catch (failure) {
      setError((failure as Error).message);
      setBusy(null);
    }
  };
  return (
    <section className={styles.section} id="trained-locally">
      <h2>Saved trained policies</h2>
      <p>
        Your completed RoboAgent runs and prepared RoboPolicy models appear here
        automatically. Each policy opens with its saved robot, environment and
        controls. A prepared release may have been trained elsewhere. Saved
        evaluation numbers belong to its source run, not a fresh local test.
      </p>
      <div className={styles.actions}>
        <button
          className={styles.secondaryButton}
          disabled={loading || busy !== null}
          onClick={() => void refresh().catch(() => {})}
        >
          Refresh trained policies
        </button>
      </div>
      {loading && <p role="status">Finding trained policies…</p>}
      {(loadError || error) && <p role="alert">{error || loadError}</p>}
      {!loading && !loadError && data?.models.length === 0 && (
        <p>No completed trained policies were found on this server yet.</p>
      )}
      <div className={`${styles.grid} ${styles.twoColumns}`}>
        {data?.models.map((model) => (
          <article
            className={styles.card}
            key={model.id}
            data-testid="trained-policy-card"
          >
            <div className={styles.cardContent}>
              <SourceBadge
                origin={model.origin === "RoboAgent" ? "workspace" : "imported"}
              >
                {model.origin === "RoboAgent"
                  ? "Your workspace · training run"
                  : "Saved release · source run below"}
              </SourceBadge>
              <span className={styles.tag}>
                Saved trained policy · {model.origin}
              </span>
              <h3>{model.name}</h3>
              <dl className={local.facts}>
                <dt>Robot & environment</dt>
                <dd>
                  {model.robots.join(", ")} · {model.task}
                </dd>
                <dt>Training</dt>
                <dd>
                  {model.interaction_steps != null
                    ? `${model.interaction_steps} interaction steps · `
                    : model.updates !== null
                      ? `${model.updates} updates · `
                      : ""}
                  seed {model.seed}
                </dd>
                <dt>Source run</dt>
                <dd>{model.run}</dd>
                {model.trials !== null && model.successes !== null && (
                  <>
                    <dt>Saved evaluation</dt>
                    <dd>
                      {model.successes}/{model.trials} successful trials
                    </dd>
                  </>
                )}
              </dl>
              {!model.ready && <p>{model.reason}</p>}
              <div className={styles.actions}>
                <button
                  className={styles.primary}
                  disabled={!model.ready || busy !== null}
                  onClick={() => void open(model, true)}
                >
                  {busy === model.id ? "Opening policy…" : "Run simulation"}
                </button>
                <button
                  className={styles.secondaryButton}
                  disabled={!model.ready || busy !== null}
                  onClick={() => void open(model, false)}
                >
                  Open in workbench
                </button>
              </div>
              <p>
                The saved environment is selected automatically. Running creates
                a new simulation and recording.
              </p>
            </div>
          </article>
        ))}
      </div>
      {!!data?.warnings.length && (
        <details>
          <summary>Some saved policies could not be verified</summary>
          <ul>
            {data.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </details>
      )}
    </section>
  );
}
