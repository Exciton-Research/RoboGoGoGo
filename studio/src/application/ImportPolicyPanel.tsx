"use client";

import { useEffect, useState } from "react";
import { api } from "../workbench/client";
import type { Catalog, Graph, Job, Parameters } from "../workbench/types";
import styles from "./application.module.css";
import local from "./catalog.module.css";

type Inspection = {
  architecture: string;
  revision: string | null;
  warning: string;
  normalization: string;
  input_features: unknown;
  output_features: unknown;
  compatible_environments: { id: string; name: string }[];
};
type Imported = { id: string; graph: Graph };

export default function ImportPolicyPanel({ catalog }: { catalog: Catalog }) {
  const [source, setSource] = useState("huggingface");
  const [checkpoint, setCheckpoint] = useState("");
  const [revision, setRevision] = useState("main");
  const [profile, setProfile] = useState("smolvla-libero");
  const [device, setDevice] = useState("cuda");
  const [environment, setEnvironment] = useState("libero-spatial");
  const [config, setConfig] = useState<Parameters | null>(null);
  const [contract, setContract] = useState<Parameters | null>(null);
  const [selection, setSelection] = useState("");
  const [inspection, setInspection] = useState<Inspection | null>(null);
  const [inspected, setInspected] = useState("");
  const [imported, setImported] = useState<Imported | null>(null);
  const [importedFor, setImportedFor] = useState("");
  const [job, setJob] = useState<Job | null>(null);
  const [operation, setOperation] = useState<
    "inspect" | "create" | "check" | null
  >(null);
  const busy = operation !== null;
  const [error, setError] = useState("");
  const checkActive = !!job && ["queued", "running"].includes(job.status);
  const value = {
    source,
    checkpoint,
    revision,
    profile,
    contract,
    device,
    environment: config ? { config } : { preset: environment },
    ...(selection ? { selection } : {}),
  };
  const serialized = JSON.stringify(value);
  const inspectionKey = JSON.stringify({
    source,
    checkpoint,
    revision,
    profile,
    contract: profile === "lerobot-contract" ? contract : null,
  });
  const current = inspected === inspectionKey;
  const currentImport = current && importedFor === serialized;
  useEffect(() => {
    setJob(null);
  }, [serialized]);
  useEffect(() => {
    if (!job || !["queued", "running"].includes(job.status)) return;
    let live = true;
    const timer = setTimeout(() => {
      api<Job>(`/jobs/${job.id}`)
        .then((value) => {
          if (live) setJob(value);
        })
        .catch((error) => {
          if (live) setError(error.message);
        });
    }, 1500);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [job]);
  useEffect(() => {
    const id = new URL(window.location.href).searchParams.get("selection");
    if (!id) return;
    let live = true;
    api<{ contract: Parameters; environment: Parameters }>(
      `/selections/${encodeURIComponent(id)}`,
    )
      .then((data) => {
        if (!live) return;
        setSelection(id);
        setContract(data.contract);
        setConfig(data.environment);
        setProfile("lerobot-contract");
        setDevice("cpu");
      })
      .catch((e) => {
        if (live) setError(e.message);
      });
    return () => {
      live = false;
    };
  }, []);
  const inspect = async () => {
    setOperation("inspect");
    setError("");
    setImported(null);
    setInspection(null);
    try {
      const result = await api<Inspection>("/policies/inspect", value);
      setInspection(result);
      setInspected(inspectionKey);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setOperation(null);
    }
  };
  const create = async () => {
    setOperation("create");
    setError("");
    try {
      setImported(
        await api<Imported>("/policies/import", {
          ...value,
          revision: inspection?.revision ?? revision,
        }),
      );
      setImportedFor(serialized);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setOperation(null);
    }
  };
  const check = async () => {
    if (!imported || !currentImport) return;
    setOperation("check");
    setError("");
    const graph = structuredClone(imported.graph);
    graph.name = `20-step interface check · ${graph.name}`.slice(0, 120);
    graph.nodes
      .filter((n) => n.type === "rollout")
      .forEach((n) => {
        n.parameters.steps = 20;
        n.parameters.seeds = [0];
      });
    try {
      setJob(await api<Job>("/jobs", graph));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setOperation(null);
    }
  };
  const loadJson = async (
    file: File | undefined,
    kind: "contract" | "environment",
  ) => {
    if (!file) return;
    try {
      const data = JSON.parse(await file.text()) as Parameters;
      if (kind === "contract") setContract(data);
      else setConfig((data.config as Parameters) ?? data);
      setError("");
    } catch {
      setError("Choose a valid JSON file");
    }
  };
  return (
    <section className={styles.section} id="import-policy">
      <h2>Import and check your policy</h2>
      <p>
        Choose an adapter with the same robot, cameras, state, action units and
        normalization as the checkpoint’s training setup. Inspection reads
        metadata only; the optional execution check downloads weights and runs
        physics.
      </p>
      <div className={local.form}>
        <label>
          Checkpoint source
          <select
            aria-label="Checkpoint source"
            value={source}
            onChange={(e) => setSource(e.target.value)}
          >
            <option value="huggingface">Hugging Face public model</option>
            <option value="local">Local directory on this server</option>
          </select>
        </label>
        <label>
          Checkpoint
          <input
            value={checkpoint}
            onChange={(e) => setCheckpoint(e.target.value)}
            placeholder={
              source === "local"
                ? "/path/to/checkpoint/snapshot"
                : "owner/model"
            }
          />
        </label>
        {source === "huggingface" && (
          <label>
            Revision
            <input
              value={revision}
              onChange={(e) => setRevision(e.target.value)}
            />
          </label>
        )}
        <label>
          Adapter profile
          <select
            aria-label="Adapter profile"
            value={profile}
            onChange={(e) => setProfile(e.target.value)}
          >
            {catalog.models
              .filter(
                (m) =>
                  !["ufactory-ddpg", "sb3-panda-tqc"].includes(m.architecture),
              )
              .map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            <option value="lerobot-contract">
              ACT checkpoint with training dataset contract
            </option>
          </select>
        </label>
        {profile === "lerobot-contract" && (
          <label>
            Training dataset contract (robogogogo.json)
            <input
              type="file"
              accept=".json,application/json"
              onChange={(e) => void loadJson(e.target.files?.[0], "contract")}
            />
            <small>
              {contract
                ? "Training contract loaded; runtime checks exact native semantics."
                : "Required. Matching dimensions alone cannot establish compatibility."}
            </small>
          </label>
        )}
        <label>
          Environment
          <select
            aria-label="Environment"
            value={config ? "custom" : environment}
            onChange={(e) => {
              setConfig(null);
              setEnvironment(e.target.value);
            }}
          >
            {config && (
              <option value="custom">Imported environment configuration</option>
            )}
            {catalog.presets.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>
        </label>
        <label>
          Or import environment TaskConfig JSON
          <input
            type="file"
            accept=".json,application/json"
            onChange={(e) => void loadJson(e.target.files?.[0], "environment")}
          />
        </label>
        <label>
          Inference device
          <select
            aria-label="Inference device"
            value={device}
            onChange={(e) => setDevice(e.target.value)}
          >
            <option value="cpu">CPU</option>
            <option value="cuda">CUDA GPU</option>
          </select>
        </label>
        <div className={styles.actions}>
          <button
            className={styles.primary}
            disabled={busy || !checkpoint.trim()}
            onClick={() => void inspect()}
          >
            {operation === "inspect"
              ? "Inspecting metadata…"
              : "Inspect checkpoint"}
          </button>
        </div>
        {inspection && (
          <div role="status">
            <p>
              {inspection.architecture} ·{" "}
              {inspection.revision
                ? `Pinned commit ${inspection.revision}`
                : "Local files; no immutable Hub revision"}
            </p>
            <p>{inspection.normalization}</p>
            <p>{inspection.warning}</p>
            {!!inspection.compatible_environments.length && (
              <p>
                Declared environment profiles:{" "}
                {inspection.compatible_environments
                  .map((e) => e.name)
                  .join(", ")}
              </p>
            )}
            <details>
              <summary>Declared checkpoint inputs and outputs</summary>
              <pre>
                {JSON.stringify(
                  {
                    inputs: inspection.input_features,
                    outputs: inspection.output_features,
                  },
                  null,
                  2,
                )}
              </pre>
            </details>
            {!current && (
              <p>
                Checkpoint settings changed. Inspect again before creating a
                workflow.
              </p>
            )}
            <button
              className={styles.primary}
              disabled={busy || !current}
              onClick={() => void create()}
            >
              {operation === "create"
                ? "Creating workflow…"
                : "Create policy workflow"}
            </button>
          </div>
        )}
        {imported && currentImport && (
          <div className={styles.actions}>
            <a
              className={styles.primary}
              href={`/workbench/?policy=${imported.id}`}
            >
              Open imported workflow
            </a>
            <button
              className={styles.secondaryButton}
              disabled={busy || checkActive}
              onClick={() => void check()}
            >
              {operation === "check"
                ? "Submitting check…"
                : checkActive
                  ? "Interface check running…"
                  : "Run 20-step interface check"}
            </button>
            {selection && (
              <a
                className={styles.secondaryButton}
                href={`/compare/?retest=${imported.id}`}
              >
                Compare original and updated checkpoint
              </a>
            )}
          </div>
        )}
        {imported && current && !currentImport && (
          <p>
            Environment or device changed. Create a new workflow to use these
            settings; the inspected checkpoint metadata still applies.
          </p>
        )}
        {job && (
          <div role="status">
            <p>
              <strong>
                Interface check{" "}
                {job.status === "succeeded" ? "completed" : job.status}
              </strong>
            </p>
            {["queued", "running"].includes(job.status) ? (
              Object.entries(job.nodes)
                .filter(([, node]) => node.status === "running")
                .map(([id, node]) => (
                  <p key={id}>
                    {node.message}
                    {node.progress?.step !== undefined
                      ? ` · step ${node.progress.step}/${node.progress.max_steps ?? 20}`
                      : ""}
                  </p>
                ))
            ) : job.status === "succeeded" ? (
              <p>
                The policy and simulator executed. This short check does not
                establish task performance.
              </p>
            ) : (
              <p>
                {job.error ??
                  "The check did not complete. Open its logs for details."}
              </p>
            )}
            <a href={`/workbench/?job=${job.id}`}>
              Track progress, logs and recording
            </a>
          </div>
        )}
        {error && <p role="alert">{error}</p>}
      </div>
    </section>
  );
}
