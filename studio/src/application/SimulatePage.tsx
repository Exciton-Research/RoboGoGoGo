"use client";

import { useCallback, useEffect, useState } from "react";
import { api } from "../workbench/client";
import RobotScene from "../workbench/RobotScene";
import type { Catalog, Graph, Job, Recording } from "../workbench/types";
import { useResource } from "./useResource";
import styles from "./application.module.css";
import SourceBadge from "./SourceBadge";
import flow from "./flow.module.css";
import { graphOrigin } from "./provenance";

type Saved = { models: { id: string; name: string; ready: boolean }[] };
const activeStatuses = new Set(["queued", "running", "cancelling"]);

export default function SimulatePage() {
  const catalog = useResource<Catalog>("/catalog");
  const saved = useResource<Saved>("/trained-policies");
  const [route, setRoute] = useState<string | null>(null);
  const [graph, setGraph] = useState<Graph | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [log, setLog] = useState("");
  const [requirements, setRequirements] = useState("");
  const [recordings, setRecordings] = useState<Recording[]>([]);
  const navigate = useCallback((search: string) => {
    history.pushState(null, "", "/simulate/" + search);
    setRoute(search);
  }, []);
  useEffect(() => {
    const load = () => setRoute(location.search);
    load();
    window.addEventListener("popstate", load);
    return () => window.removeEventListener("popstate", load);
  }, []);
  useEffect(() => {
    if (!catalog.data || route === null) return;
    let live = true;
    setError("");
    setGraph(null);
    setJob(null);
    setRecordings([]);
    setLog("");
    setRequirements("");
    const query = new URLSearchParams(route);
    void (async () => {
      let value: Graph;
      if (query.has("job")) {
        const current = await api<Job>(
          `/jobs/${encodeURIComponent(query.get("job")!)}`,
        );
        if (!live) return;
        setJob(current);
        value = current.graph;
      } else if (query.has("trained")) {
        value = (
          await api<{ graph: Graph }>(
            `/trained-policies/${encodeURIComponent(query.get("trained")!)}/open`,
            {},
          )
        ).graph;
      } else if (query.has("preset")) {
        const options = await api<{
          options: {
            recommended: boolean;
            graph: Graph;
            requirements?: string;
          }[];
        }>("/recommendations", { parameters: { preset: query.get("preset") } });
        const recommendation =
          options.options.find((o) => o.recommended) ?? options.options[0];
        if (!recommendation)
          throw new Error(
            "No compatible controls were found for this environment.",
          );
        value = recommendation.graph;
        if (live) setRequirements(recommendation.requirements ?? "");
      } else {
        const id = query.get("template") ?? "sb3-panda-push";
        const selected = catalog.data!.templates.find((t) => t.id === id);
        if (!selected)
          throw new Error(
            "This simulation is unavailable. Choose another task below.",
          );
        value = selected.graph;
        if (live) setRequirements(selected.requirements);
      }
      if (live) setGraph(value);
    })().catch((e) => {
      if (live) setError((e as Error).message);
    });
    return () => {
      live = false;
    };
  }, [catalog.data, route]);
  const jobId = job?.id;
  const jobStatus = job?.status;
  useEffect(() => {
    if (!jobId) return;
    let live = true,
      fetching = false;
    const refresh = async () => {
      if (fetching) return;
      fetching = true;
      try {
        const [current, text] = await Promise.all([
          api<Job>(`/jobs/${jobId}`),
          api<{ text: string }>(`/jobs/${jobId}/log`),
        ]);
        if (!live) return;
        setJob(current);
        setLog(text.text);
        if (!activeStatuses.has(current.status)) {
          const episodes = await api<Recording[]>(`/jobs/${jobId}/recordings`);
          if (live) setRecordings(episodes);
        }
      } catch (e) {
        if (live) setError((e as Error).message);
      } finally {
        fetching = false;
      }
    };
    void refresh();
    const timer = activeStatuses.has(jobStatus ?? "")
      ? setInterval(() => void refresh(), 2000)
      : null;
    return () => {
      live = false;
      if (timer) clearInterval(timer);
    };
  }, [jobId, jobStatus]);
  const active = !!job && activeStatuses.has(job.status);
  const task = graph?.nodes.find((n) => n.type === "task");
  const config = (task?.parameters.config ??
    catalog.data?.presets.find((p) => p.id === task?.parameters.preset)
      ?.config) as Record<string, unknown> | undefined;
  const trainingPreset = catalog.data?.presets.find(
    (p) =>
      p.config.backend === config?.backend &&
      p.config.task === config?.task &&
      JSON.stringify(p.config.robots) === JSON.stringify(config?.robots),
  );
  const canTrain =
    trainingPreset &&
    ["robosuite", "gym-robotics"].includes(String(config?.backend)) &&
    !(config?.kwargs as Record<string, unknown> | undefined)?.policy_profile;
  const baseline = graph?.nodes.some(
    (n) =>
      n.type === "policy" &&
      ["motion", "random", "zero"].includes(String(n.parameters.kind)),
  );
  const recorded = graphOrigin(graph) === "example";
  const progress =
    job && Object.values(job.nodes).find((n) => n.status === "running");
  const run = async () => {
    if (!graph) return;
    setBusy(true);
    setError("");
    try {
      const next = await api<Job>("/jobs", graph);
      navigate(`?job=${next.id}`);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const selection = new URLSearchParams(route ?? "");
  const currentChoice = job
    ? `job:${job.id}`
    : selection.has("trained")
      ? `trained:${selection.get("trained")}`
      : selection.has("preset")
        ? `preset:${selection.get("preset")}`
        : `template:${selection.get("template") ?? "sb3-panda-push"}`;
  return (
    <main className={styles.page}>
      <section className={styles.intro}>
        <span className={styles.eyebrow}>SIMULATE</span>
        {graph && (
          <SourceBadge
            origin={
              job || recorded
                ? graphOrigin(graph)
                : selection.has("trained")
                  ? "imported"
                  : "published"
            }
          >
            {recorded
              ? "Bundled example · supplied recording"
              : job
                ? undefined
                : selection.has("trained")
                  ? "Saved policy · ready to run"
                  : "Starter setup · no run yet"}
          </SourceBadge>
        )}
        <h1>{job ? job.name : "Choose a task. Watch the robot."}</h1>
        <p>
          {job
            ? "Watch the camera, follow setup progress and replay the saved result."
            : "Start with a pretrained policy. Its matching robot and environment are selected automatically."}
        </p>
      </section>
      <div className={flow.picker}>
        <label>
          Robot task and policy
          <select
            aria-label="Robot task and policy"
            value={currentChoice}
            disabled={active || busy}
            onChange={(e) => {
              const [kind, ...value] = e.target.value.split(":");
              navigate(
                `?${kind === "trained" ? "trained" : kind}=${encodeURIComponent(value.join(":"))}`,
              );
            }}
          >
            {job && (
              <option value={`job:${job.id}`}>{job.name} · saved run</option>
            )}
            {selection.has("template") &&
              !["sb3-panda-push", "sb3-panda-pick-place", "vla-demo"].includes(
                selection.get("template")!,
              ) && (
                <option value={`template:${selection.get("template")}`}>
                  {catalog.data?.templates.find(
                    (t) => t.id === selection.get("template"),
                  )?.graph.name ?? selection.get("template")}
                </option>
              )}
            <optgroup label="Recommended starters">
              <option value="template:sb3-panda-push">
                Panda · Push a block · pretrained CPU policy
              </option>
              <option value="template:sb3-panda-pick-place">
                Panda · Pick and place · pretrained CPU policy
              </option>
              <option value="template:vla-demo">
                Panda · Recorded OpenVLA example · no simulator setup
              </option>
            </optgroup>
            <optgroup label="Saved trained policies">
              {saved.data?.models
                .filter((m) => m.ready)
                .map((m) => (
                  <option value={`trained:${m.id}`} key={m.id}>
                    {m.name}
                  </option>
                ))}
            </optgroup>
            <optgroup label="Native environments · policy availability varies">
              {catalog.data?.presets.map((p) => (
                <option value={`preset:${p.id}`} key={p.id}>
                  {p.name}
                </option>
              ))}
            </optgroup>
          </select>
        </label>
        {job && (
          <p>
            Selected run: {job.id.slice(0, 8)} ·{" "}
            {job.status === "succeeded" ? "finished" : job.status}. Its saved
            robot and policy are used below.
          </p>
        )}
        {baseline && (
          <p>
            This environment has movement-check controls selected. They test
            motion and recording; a compatible learned policy is needed to solve
            the task.
          </p>
        )}
        {!job && requirements && <p>{requirements}</p>}
        {!job && !recorded && (
          <p>
            First use prepares dependencies and downloads the selected policy.
            The camera starts when setup is ready.
          </p>
        )}
        {catalog.loading && !catalog.data && (
          <p role="status">Loading simulation choices…</p>
        )}
        {(error || catalog.error) && (
          <div role="alert">
            <p>{error || catalog.error}</p>
            <button
              className={styles.secondaryButton}
              onClick={() => {
                setRoute(route === null ? "" : route);
                void catalog.refresh().catch(() => {});
              }}
            >
              Retry loading simulation
            </button>
          </div>
        )}
        <div className={styles.actions}>
          <button
            className={styles.primary}
            disabled={!graph || busy || active}
            onClick={() => void run()}
          >
            {busy
              ? "Starting…"
              : job
                ? "Run again"
                : recorded
                  ? "Watch recording"
                  : baseline
                    ? "Run motion check"
                    : "Run simulation"}
          </button>
          {active && (
            <button
              className={styles.secondaryButton}
              disabled={busy}
              onClick={async () => {
                setBusy(true);
                try {
                  setJob(await api<Job>(`/jobs/${job!.id}/cancel`, {}));
                } catch (e) {
                  setError((e as Error).message);
                } finally {
                  setBusy(false);
                }
              }}
            >
              Stop simulation
            </button>
          )}
          {canTrain && (
            <a
              className={styles.secondaryButton}
              href={`/train/?train=${trainingPreset.id}`}
            >
              Train this task
            </a>
          )}
          <button
            className={styles.secondaryButton}
            disabled={!graph || busy}
            onClick={async () => {
              setBusy(true);
              try {
                const draft = await api<{ id: string }>("/drafts", graph);
                location.assign(
                  job
                    ? `/workbench/?job=${job.id}`
                    : `/workbench/?draft=${draft.id}`,
                );
              } catch (e) {
                setError((e as Error).message);
                setBusy(false);
              }
            }}
          >
            Advanced editor
          </button>
        </div>
      </div>
      {graph && catalog.data && (
        <div className={flow.simulation}>
          <div className={flow.viewer}>
            <RobotScene
              guided
              catalog={catalog.data}
              graph={graph}
              job={job}
              onPreview={setJob}
              onSelectControl={() =>
                location.assign(
                  job ? `/workbench/?job=${job.id}` : "/workbench/",
                )
              }
              onChooseTemplate={() => {}}
            />
          </div>
          <section aria-label="Simulation progress">
            {job && <SourceBadge origin={graphOrigin(graph)} />}
            {recorded && (
              <p>
                This is a supplied recording. Replaying it does not create a new
                evaluation; outcomes below belong to the original example.
              </p>
            )}
            <h2>
              {job
                ? active
                  ? "Simulation in progress"
                  : "Run result"
                : "Ready when you are"}
            </h2>
            <p role="status">
              {progress?.message ??
                (job
                  ? job.status === "succeeded"
                    ? recorded
                      ? "Example replay ready. Original outcomes shown below."
                      : recordings.length
                        ? "Simulation finished. Your recording is ready."
                        : "Workflow finished. Check saved artifacts and logs."
                    : job.status
                  : "Press Run simulation to begin.")}
            </p>
            {active && (
              <progress
                className={flow.progress}
                aria-label="Simulation progress"
                {...(progress?.progress?.max_steps
                  ? {
                      max: progress.progress.max_steps,
                      value: progress.progress.step ?? 0,
                    }
                  : {})}
              />
            )}
            {job?.error && <p role="alert">{job.error}</p>}
            {recordings.length > 0 && (
              <>
                <h3>
                  {recorded ? "Recorded example" : "Native task outcomes"}
                </h3>
                <ul>
                  {recordings.map((r, index) => (
                    <li key={r.path}>
                      Trial {index + 1} · seed {r.seed} ·{" "}
                      {r.success === null
                        ? "Outcome unknown"
                        : r.success
                          ? "Task succeeded"
                          : "Task not achieved"}{" "}
                      · {r.steps} steps
                    </li>
                  ))}
                </ul>
                <p>
                  Use Play recording under the camera to replay or seek frames.
                </p>
                <div className={styles.actions}>
                  <a href="/simulate/" className={styles.secondaryButton}>
                    Try another task
                  </a>
                  <a href="/compare/" className={styles.secondaryButton}>
                    Compare runs
                  </a>
                  {!canTrain && <a href="/train/">Explore training tasks</a>}
                  <a href={`/datasets/?run=${job?.id ?? ""}`}>
                    Use recorded data
                  </a>
                </div>
              </>
            )}
            {job && (
              <details open={job.status === "failed"}>
                <summary>Setup and run log</summary>
                <pre className={flow.log} aria-label="Simulation log">
                  {log || "Waiting for the worker to report progress…"}
                </pre>
              </details>
            )}
          </section>
        </div>
      )}
    </main>
  );
}
