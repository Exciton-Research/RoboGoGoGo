"use client";

import { useResource } from "./useResource";
import OnlineTrainingPanel from "./OnlineTrainingPanel";
import type { Catalog } from "../workbench/types";
import styles from "./application.module.css";

export default function TrainPage() {
  const { data, error, loading, refresh } = useResource<Catalog>("/catalog");
  return (
    <main className={styles.page}>
      {loading && !data && <p role="status">Loading training tasks…</p>}
      {error && (
        <div role="alert">
          <h1>Training is temporarily unavailable</h1>
          <p>{error}</p>
          <button
            className={styles.secondaryButton}
            onClick={() => void refresh().catch(() => {})}
          >
            Retry loading training
          </button>
        </div>
      )}
      {data && <OnlineTrainingPanel presets={data.presets} />}
    </main>
  );
}
