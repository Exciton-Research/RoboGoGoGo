"use client";

import { useEffect, useState } from "react";
import SourceBadge from "./SourceBadge";
import { useAppRuntime } from "./AppRuntime";
import {
  graphOrigin,
  activeStatuses as active,
  statusLabel,
} from "./provenance";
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

export default function ActivityList({
  compact = false,
}: {
  compact?: boolean;
}) {
  const { activity } = useAppRuntime();
  const activityKey = JSON.stringify(activity);
  const [filter, setFilter] = useState("all");
  const [query, setQuery] = useState("");
  const jobs = useResource<Job[]>("/jobs");
  const learning = useResource<Learning[]>("/online-training");
  const items = [
    ...(jobs.data ?? []).map((j) => ({
      id: j.id,
      name: j.name,
      status: j.status,
      created: j.created_at,
      kind:
        graphOrigin(j.graph) === "example"
          ? "Example replay"
          : j.graph.nodes.some((n) => n.type === "rollout")
            ? "Simulation"
            : "Workflow",
      origin: graphOrigin(j.graph),
      detail:
        graphOrigin(j.graph) === "example"
          ? "Supplied recording; no new robot evaluation"
          : "Saved activity; open to inspect artifacts and task outcomes",
      href: `/simulate/?job=${j.id}`,
    })),
    ...(learning.data ?? []).map((r) => ({
      id: r.id,
      name: `${r.request.environment.robots.join(" + ")} · ${r.request.environment.task}`,
      status: r.status,
      created: r.created_at,
      kind: "Training",
      origin: "workspace" as const,
      detail: `${r.request.algorithm.toUpperCase()} · ${(r.progress?.steps ?? 0).toLocaleString()} / ${r.request.steps.toLocaleString()} interactions`,
      href: `/train/?run=${r.id}`,
    })),
  ].sort(
    (a, b) =>
      Number(active.has(b.status)) - Number(active.has(a.status)) ||
      b.created - a.created,
  );
  const filtered = items.filter(
    (item) =>
      (filter === "all" ||
        (filter === "active"
          ? active.has(item.status)
          : filter === "attention"
            ? ["failed", "interrupted"].includes(item.status)
            : item.origin === filter)) &&
      `${item.name} ${item.id} ${item.kind} ${statusLabel(item.status)}`
        .toLowerCase()
        .includes(query.toLowerCase()),
  );
  useEffect(() => {
    if (activityKey === "null") return;
    void jobs.refresh().catch(() => {});
    void learning.refresh().catch(() => {});
  }, [activityKey, jobs.refresh, learning.refresh]);
  const hasActive = items.some((item) => active.has(item.status));
  useEffect(() => {
    if (!hasActive) return;
    let fetching = false;
    const timer = setInterval(async () => {
      if (fetching) return;
      fetching = true;
      await Promise.allSettled([jobs.refresh(), learning.refresh()]);
      fetching = false;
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
      {!compact && (
        <div className={flow.filters}>
          <label>
            Find a run
            <input
              aria-label="Find a run"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Task, run ID or status"
            />
          </label>
          <label>
            Show
            <select
              aria-label="Filter runs"
              value={filter}
              onChange={(e) => setFilter(e.target.value)}
            >
              <option value="all">All recent work</option>
              <option value="workspace">Your workspace results</option>
              <option value="example">Bundled example replays</option>
              <option value="active">Active</option>
              <option value="attention">Needs attention</option>
              <option value="unknown">Source unverified</option>
              <option value="mixed">Mixed sources</option>
            </select>
          </label>
          <p>
            Showing {filtered.length} of {items.length} recent runs. Up to 100
            workflows and 100 training experiments; live totals above include
            all saved work.
          </p>
        </div>
      )}
      {!compact && items.length > 0 && !filtered.length && (
        <p>No runs match this view. Change the filter or search.</p>
      )}
      <div className={flow.activity}>
        {filtered.slice(0, compact ? 4 : filtered.length).map((item) => (
          <a
            className={flow.activityRow}
            href={item.href}
            key={item.kind + item.id}
            data-origin={item.origin}
            data-status={item.status}
          >
            <span>
              <SourceBadge origin={item.origin} />
              <small>
                {item.kind} · {item.id.slice(0, 8)}
              </small>
              <strong>{item.name}</strong>
              <small>{item.detail}</small>
            </span>
            <span>
              <strong
                data-state={
                  active.has(item.status)
                    ? "active"
                    : ["failed", "interrupted"].includes(item.status)
                      ? "attention"
                      : "finished"
                }
              >
                {statusLabel(item.status)}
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
