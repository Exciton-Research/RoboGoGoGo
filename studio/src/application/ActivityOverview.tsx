"use client";
import { useAppRuntime } from "./AppRuntime";
import { statusLabel } from "./provenance";
import flow from "./flow.module.css";
export default function ActivityOverview() {
  const { activity, activeRuns } = useAppRuntime();
  return (
    <section className={flow.overview} aria-label="Live workspace status">
      <h2>
        {activeRuns === null
          ? "Live status unavailable"
          : `${activeRuns} active ${activeRuns === 1 ? "run" : "runs"}`}
      </h2>
      {activity ? (
        <>
          <p>
            {activity.workflows.active.length} workflows ·{" "}
            {activity.training.active.length} training experiments active.
            Counts update every 4 seconds.
          </p>
          <div className={flow.statusCounts}>
            {Object.entries(activity).map(([kind, group]) => (
              <div key={kind}>
                <strong>
                  {kind === "workflows"
                    ? "Simulations & workflows"
                    : "Training"}{" "}
                  · {group.total} saved
                </strong>
                <p>
                  {Object.entries(group.statuses)
                    .map(
                      ([status, count]) =>
                        `${count} ${statusLabel(status).toLowerCase()}`,
                    )
                    .join(" · ") || "No saved runs"}
                </p>
                {group.active.map((run) => (
                  <a
                    className={flow.activeLink}
                    key={run.id}
                    href={
                      kind === "training"
                        ? `/train/?run=${run.id}`
                        : `/simulate/?job=${run.id}`
                    }
                  >
                    {statusLabel(run.status)} · {run.name ?? run.id.slice(0, 8)}{" "}
                    · Open
                  </a>
                ))}
              </div>
            ))}
          </div>
        </>
      ) : (
        <p>
          Live status could not be loaded yet. Retrying automatically; you can
          still open saved work below.
        </p>
      )}
    </section>
  );
}
