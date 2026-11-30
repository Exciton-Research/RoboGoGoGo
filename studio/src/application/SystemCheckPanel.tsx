"use client";

import { useEffect, useState } from "react";
import { api } from "../workbench/client";
import type { Job } from "../workbench/types";
import { useResource } from "./useResource";
import styles from "./application.module.css";
import local from "./catalog.module.css";

type Report = {
  application_version: string;
  python_version: string;
  platform: string;
  architecture: string;
  ready: boolean;
  core_ready?: boolean;
  checks: {
    id: string;
    label: string;
    status: string;
    message: string;
    free_gb?: number;
  }[];
  runtimes: {
    id: string;
    state: string;
    message: string;
    package_version?: string;
    setup_verified?: boolean;
  }[];
  checked_runtime?: {
    id: string;
    state: string;
    message: string;
    imports?: { ok: boolean; module?: string; error_type?: string };
  } | null;
  gpu: {
    available: boolean;
    devices: {
      name: string;
      memory_free_mb: number;
      memory_total_mb: number;
    }[];
  };
  scope: string;
};
const active = (job: Job) => ["queued", "running"].includes(job.status);
export default function SystemCheckPanel() {
  const resource = useResource<Report>("/system-check");
  const [checked, setChecked] = useState<Report | null>(null);
  const [runtime, setRuntime] = useState("ufactory");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [job, setJob] = useState<Job | null>(null);
  const report = checked ?? resource.data;
  const coreReady =
    !!report &&
    (report.core_ready ??
      report.checks
        .filter((check) => check.id !== "selected_runtime")
        .every((check) => check.status === "ok"));
  useEffect(() => {
    if (!job || !active(job)) return;
    let live = true;
    const timer = setTimeout(
      () =>
        api<Job>(`/jobs/${job.id}`)
          .then((value) => {
            if (live) setJob(value);
          })
          .catch((e) => {
            if (live) setError(e.message);
          }),
      1000,
    );
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [job]);
  const check = async () => {
    setBusy(true);
    setError("");
    setMessage("");
    try {
      setChecked(
        await api<Report>(
          `/system-check?runtime=${encodeURIComponent(runtime)}`,
        ),
      );
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const selfTest = async () => {
    setError("");
    setBusy(true);
    try {
      setJob(await api<Job>("/self-test", {}));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <section
      className={local.form}
      id="diagnostics"
      aria-label="Installation diagnostics"
    >
      <h2>Installation and runtime checks</h2>
      <p>
        Check local software and storage before troubleshooting a policy.
        Optional runtimes are prepared when needed. These checks do not download
        models or call a cloud provider.
      </p>
      {(error || resource.error) && (
        <p role="alert">{error || resource.error}</p>
      )}
      {resource.loading && !report && (
        <p role="status">Checking installation…</p>
      )}
      {report && (
        <>
          <p role="status">
            <strong>
              {report.ready
                ? "Checked installation is ready"
                : "Some checks need attention"}
            </strong>{" "}
            · robogogogo {report.application_version} · Python{" "}
            {report.python_version} · {report.platform} {report.architecture}
          </p>
          <dl className={local.facts}>
            {report.checks.map((check) => (
              <div key={check.id} className={local.checkRow}>
                <dt>
                  {check.label} · {check.status}
                </dt>
                <dd>
                  {check.message}
                  {check.free_gb !== undefined
                    ? ` Approximately ${check.free_gb} GB filesystem space free.`
                    : ""}
                </dd>
              </div>
            ))}
          </dl>
          <p>
            {report.gpu.available
              ? report.gpu.devices
                  .map(
                    (device) =>
                      `${device.name}: ${Math.round(device.memory_free_mb / 1024)} / ${Math.round(device.memory_total_mb / 1024)} GB free`,
                  )
                  .join("; ")
              : "No NVIDIA GPU reported. Recorded examples and CPU workflows remain available."}
          </p>
          <details>
            <summary>Optional runtime readiness</summary>
            <div
              className={local.tableWrap}
              role="region"
              aria-label="Optional runtime readiness"
              tabIndex={0}
            >
              <table>
                <thead>
                  <tr>
                    <th>Runtime</th>
                    <th>Status</th>
                    <th>Next step</th>
                  </tr>
                </thead>
                <tbody>
                  {report.runtimes.map((row) => (
                    <tr key={row.id}>
                      <td>{row.id}</td>
                      <td>{row.state.replaceAll("_", " ")}</td>
                      <td>{row.message}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
          <label>
            Runtime to check
            <select
              aria-label="Runtime to check"
              value={runtime}
              onChange={(e) => setRuntime(e.target.value)}
            >
              {report.runtimes.map((row) => (
                <option key={row.id} value={row.id}>
                  {row.id}
                </option>
              ))}
            </select>
          </label>
          {report.checked_runtime && (
            <p>
              {report.checked_runtime.id}: {report.checked_runtime.message}
              {report.checked_runtime.imports?.error_type
                ? ` ${report.checked_runtime.imports.error_type}${report.checked_runtime.imports.module ? ` importing ${report.checked_runtime.imports.module}` : ""}.`
                : ""}
            </p>
          )}
          <p>{report.scope}</p>
        </>
      )}
      <div className={styles.actions}>
        <button
          className={styles.secondaryButton}
          disabled={busy || resource.loading}
          onClick={() => {
            setChecked(null);
            setError("");
            void resource.refresh().catch(() => {});
          }}
        >
          Refresh installation check
        </button>
        <button
          className={styles.secondaryButton}
          disabled={busy || !report}
          onClick={() => void check()}
        >
          {busy ? "Checking…" : "Check selected runtime imports"}
        </button>
        <button
          className={styles.primary}
          disabled={busy || !coreReady || (!!job && active(job))}
          onClick={() => void selfTest()}
        >
          Run recorded workflow self-test
        </button>
        {report && (
          <button
            className={styles.secondaryButton}
            onClick={async () => {
              try {
                await navigator.clipboard.writeText(
                  JSON.stringify(report, null, 2),
                );
                setMessage(
                  "Diagnostic report copied. Environment variables and logs are excluded.",
                );
              } catch {
                setMessage(
                  "Clipboard unavailable. Use robogogogo doctor --json in the app environment.",
                );
              }
            }}
          >
            Copy diagnostic report
          </button>
        )}
        <a
          className={styles.secondaryButton}
          href="/workbench/?template=ufactory-ddpg-reach"
        >
          Open CPU physics and policy check
        </a>
      </div>
      {message && <p role="status">{message}</p>}
      {job && (
        <div role="status">
          <p>
            <strong>Recorded workflow self-test · {job.status}</strong>
          </p>
          {Object.entries(job.nodes)
            .filter(([, node]) => ["running", "failed"].includes(node.status))
            .map(([id, node]) => (
              <p key={id}>{node.message}</p>
            ))}
          {job.status === "succeeded" && (
            <p>
              Recorded archive, workflow execution and report generation passed.
              Fresh physics and model inference were not tested.
            </p>
          )}
          {job.error && <p>{job.error}</p>}
          <a href={`/workbench/?job=${job.id}`}>
            Open self-test artifacts and logs
          </a>
        </div>
      )}
    </section>
  );
}
