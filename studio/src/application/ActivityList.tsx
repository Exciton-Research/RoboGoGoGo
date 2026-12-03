"use client";

import { useEffect } from "react";
import { useResource } from "./useResource";
import type { Job } from "../workbench/types";
import styles from "./application.module.css";
import flow from "./flow.module.css";

type Learning = {
  id: string;
  status: string;
  created_at: number;
  request: {
    algorithm: string;
    environment: { task: string; robots: string[] };
    steps: number;
  };
  progress?: { steps: number };
};
const active = new Set([
  "queued",
  "setting_up",
  "running",
  "cancelling",
  "exporting",
]);

export default function ActivityList({
  compact = false,
}: {
  compact?: boolean;
}) {
  const jobs = useResource<Job[]>("/jobs");
  const learning = useResource<Learning[]>("/online-training");
  const items = [
    ...(jobs.data ?? []).map((j) => ({
      id: j.id,
      name: j.name,
      status: j.status,
      created: j.created_at,
      kind: "Simulation",
      detail: "Camera, recording and native outcomes",
      href: `/simulate/?job=${j.id}`,
    })),
    ...(learning.data ?? []).map((r) => ({
      id: r.id,
      name: `${r.request.environment.robots.join(" + ")} · ${r.request.environment.task}`,
      status: r.status,
      created: r.created_at,
      kind: "Training",
      detail: `${r.request.algorithm.toUpperCase()} · ${(r.progress?.steps ?? 0).toLocaleString()} / ${r.request.steps.toLocaleString()} interactions`,
      href: `/train/?run=${r.id}`,
    })),
  ].sort(
    (a, b) =>
      Number(active.has(b.status)) - Number(active.has(a.status)) ||
      b.created - a.created,
  );
  const hasActive = items.some((i) => active.has(i.status));
  useEffect(() => {
    if (!hasActive) return;
    const timer = setInterval(() => {
      void jobs.refresh().catch(() => {});
      void learning.refresh().catch(() => {});
    }, 4000);
    return () => clearInterval(timer);
  }, [hasActive, jobs.refresh, learning.refresh]);
  return (
    <section
      aria-label={compact ? "Recent work" : "Simulation and training history"}
    >
      {(jobs.error || learning.error) && (
        <div role="alert">
          <p>{jobs.error || learning.error}</p>
          <button
            className={styles.secondaryButton}
            onClick={() => {
              void jobs.refresh().catch(() => {});
              void learning.refresh().catch(() => {});
            }}
          >
            Retry loading activity
          </button>
        </div>
      )}
      {!items.length && (jobs.loading || learning.loading) && (
        <p role="status">Loading your work…</p>
      )}
      {!items.length &&
        !jobs.loading &&
        !learning.loading &&
        !jobs.error &&
        !learning.error && (
          <div className={flow.empty}>
            <h3>Your work will appear here.</h3>
            <p>
              Start a simulation or training run. Recordings and checkpoints are
              saved automatically.
            </p>
            <a href="/simulate/" className={styles.secondaryButton}>
              Choose a simulation
            </a>
          </div>
        )}
      <div className={flow.activity}>
        {items.slice(0, compact ? 4 : items.length).map((item) => (
          <a
            className={flow.activityRow}
            href={item.href}
            key={item.kind + item.id}
          >
            <span>
              <small>{item.kind}</small>
              <strong>{item.name}</strong>
              <small>{item.detail}</small>
            </span>
            <span>
              <strong>
                {item.status === "succeeded"
                  ? "Run complete"
                  : item.status === "completed"
                    ? "Training complete"
                    : item.status.replaceAll("_", " ")}
              </strong>
              <small>{new Date(item.created * 1000).toLocaleString()}</small>
            </span>
          </a>
        ))}
      </div>
      {compact && items.length > 0 && (
        <a className={styles.secondaryButton} href="/runs/">
          View all runs
        </a>
      )}
    </section>
  );
}
