"use client";

import { useState } from "react";
import { api } from "../workbench/client";
import type { Catalog, Job } from "../workbench/types";
import styles from "./application.module.css";

export default function RunStarterButton({
  template = "sb3-panda-push",
  children = "Run Panda pushing",
}: {
  template?: string;
  children?: React.ReactNode;
}) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  return (
    <div>
      <button
        className={styles.primary}
        disabled={busy}
        onClick={async () => {
          setBusy(true);
          setError("");
          try {
            const catalog = await api<Catalog>("/catalog");
            const starter = catalog.templates.find((t) => t.id === template);
            if (!starter)
              throw new Error(
                "This starter is unavailable. Choose another simulation.",
              );
            const job = await api<Job>("/jobs", starter.graph);
            location.assign(`/simulate/?job=${encodeURIComponent(job.id)}`);
          } catch (failure) {
            setError((failure as Error).message);
            setBusy(false);
          }
        }}
      >
        {busy ? "Starting simulation…" : children}
      </button>
      {error && <p role="alert">{error}</p>}
    </div>
  );
}
