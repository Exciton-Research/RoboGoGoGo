"use client";

import { useResource } from "./useResource";
import OnlineTrainingPanel from "./OnlineTrainingPanel";
import type { Catalog } from "../workbench/types";
import styles from "./application.module.css";

export default function TrainPage() {
  const { data, error, loading, refresh } = useResource<Catalog>("/catalog");
  return (
    <main className={styles.page}>
      <section className={styles.intro}>
        <span className={styles.eyebrow}>TRAIN</span>
        <h1>Learn a robot task.</h1>
        <p>
          Choose a task, give the learner an interaction budget and inspect its
          independent evaluation. Your checkpoints and training history are
          saved automatically.
        </p>
        <p>
          Training uses simulator state and native rewards. A completed run can
          still fail its task.
        </p>
      </section>
      {loading && !data && (
        <p role="status">Loading available training tasks…</p>
      )}
      {error && (
        <div role="alert">
          <p>{error}</p>
          <button
            className={styles.secondaryButton}
            onClick={() => void refresh().catch(() => {})}
          >
            Retry loading training tasks
          </button>
        </div>
      )}
      {data && <OnlineTrainingPanel presets={data.presets} />}
      <section className={styles.section}>
        <h2>Use a dataset or pretrained model</h2>
        <p>
          Browse saved models and data, import a checkpoint, or find the
          RoboPolicy commands for data-based training.
        </p>
        <div className={styles.actions}>
          <a href="/models/" className={styles.secondaryButton}>
            Model library
          </a>
          <a href="/datasets/" className={styles.secondaryButton}>
            Datasets
          </a>
          <a href="/help/#training">Training guide</a>
        </div>
      </section>
    </main>
  );
}
