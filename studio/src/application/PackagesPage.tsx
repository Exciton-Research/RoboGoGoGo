"use client";

import { useState } from "react";
import { api } from "../workbench/client";
import { useResource } from "./useResource";
import styles from "./application.module.css";
import local from "./catalog.module.css";

type Package = {
  id: string;
  version: string;
  sha256: string;
  kind: string;
  name: string;
  description: string;
  license: string;
  dependencies: { id: string; version: string }[];
};

export default function PackagesPage() {
  const {
    data,
    error: loadError,
    refresh,
  } = useResource<Package[]>("/packages");
  const [path, setPath] = useState("");
  const [budget, setBudget] = useState("2");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [installed, setInstalled] = useState("");
  const [settings, setSettings] = useState("");
  const install = async () => {
    setBusy(true);
    setError("");
    setInstalled("");
    try {
      const value = await api<Package>("/packages/install", {
        path,
        max_gb: Number(budget),
      });
      setInstalled(`${value.id} ${value.version}`);
      await refresh();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <main className={styles.page}>
      <section className={styles.intro}>
        <span className={styles.eyebrow}>PACKAGE LIBRARY</span>
        <h1>Install and share robotics experiments.</h1>
        <p>
          Packages carry environments, policies, reusable pipelines, workflows
          and execution defaults. The local platform checks their files and
          pinned dependencies before installation. Dependency bundles carry the
          complete set and install in one step. For a single-package ZIP,
          install its dependencies first.
        </p>
      </section>
      <section className={styles.section}>
        <h2>Install a local package</h2>
        <div className={local.form}>
          <label>
            Package or dependency bundle on this server
            <input
              aria-label="Package path"
              value={path}
              onChange={(e) => setPath(e.target.value)}
              placeholder="/path/to/package or package.zip"
            />
          </label>
          <label>
            Maximum size (GB)
            <input
              aria-label="Package size budget"
              type="number"
              min="0.001"
              max="100"
              value={budget}
              onChange={(e) => setBudget(e.target.value)}
            />
          </label>
        </div>
        <button
          className={styles.primary}
          disabled={busy || !path.trim()}
          onClick={() => void install()}
        >
          {busy ? "Verifying package…" : "Verify and install package"}
        </button>
        {installed && <p role="status">Installed {installed}</p>}
        {(error || loadError) && <p role="alert">{error || loadError}</p>}
        <p>
          Local packages are available in this release. Public Hub distribution
          and independent runtime adapters follow the package standard migration
          plan.
        </p>
      </section>
      {!!data?.some((p) => p.kind === "settings") && (
        <section className={styles.section}>
          <label>
            Defaults for opening workflows
            <select
              aria-label="Package settings profile"
              value={settings}
              onChange={(e) => setSettings(e.target.value)}
            >
              <option value="">Workflow defaults</option>
              {data
                .filter((p) => p.kind === "settings")
                .map((p) => (
                  <option key={p.sha256} value={p.sha256}>
                    {p.name} · {p.version}
                  </option>
                ))}
            </select>
          </label>
          <p>
            Profiles contain portable execution defaults. Credentials and local
            connections remain in workspace Settings.
          </p>
        </section>
      )}
      <div className={`${styles.grid} ${styles.twoColumns}`}>
        {data?.map((p) => (
          <article className={styles.card} key={p.sha256}>
            <div className={styles.cardContent}>
              <span className={styles.tag}>
                {p.kind} · {p.version}
              </span>
              <h2>{p.name}</h2>
              <p>{p.description}</p>
              <p>
                <code>{p.id}</code> · {p.license}
              </p>
              {p.dependencies.length > 0 && (
                <p>
                  Dependencies:{" "}
                  {p.dependencies.map((d) => `${d.id} ${d.version}`).join(", ")}
                </p>
              )}
              <div className={styles.actions}>
                {p.kind === "workflow" && (
                  <a
                    className={styles.primary}
                    href={`/workbench/?package=${p.sha256}${settings ? `&packageSettings=${settings}` : ""}`}
                  >
                    Open package workflow
                  </a>
                )}
                {p.kind === "environment" && (
                  <a
                    className={styles.secondaryButton}
                    href="/workbench/#library"
                  >
                    Browse installed environments
                  </a>
                )}
                <a
                  className={styles.secondaryButton}
                  href={`/api/workbench/packages/${p.sha256}/export`}
                >
                  Export portable ZIP
                </a>
                {p.dependencies.length > 0 && (
                  <a
                    className={styles.secondaryButton}
                    href={`/api/workbench/packages/${p.sha256}/export?include_dependencies=true`}
                  >
                    Export with dependencies
                  </a>
                )}
              </div>
            </div>
          </article>
        ))}
      </div>
      {data?.length === 0 && (
        <p>
          No packages installed yet. Existing built-in workflows remain
          available in the workbench.
        </p>
      )}
    </main>
  );
}
