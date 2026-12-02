"use client";

import { useEffect, useState, type FormEvent } from "react";
import { api } from "../workbench/client";
import { useResource } from "./useResource";
import SystemCheckPanel from "./SystemCheckPanel";
import IntegrationsPanel from "./IntegrationsPanel";
import styles from "./application.module.css";
import form from "./catalog.module.css";

type Connection = {
  id: string;
  name: string;
  configured: boolean;
  model: string;
  environment: string;
  source: string;
};
function ConnectionForm({
  connection,
  refresh,
}: {
  connection: Connection;
  refresh: () => Promise<unknown>;
}) {
  const [key, setKey] = useState("");
  const [model, setModel] = useState(connection.model);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  useEffect(() => setModel(connection.model), [connection.model]);
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setMessage("");
    setError("");
    try {
      await api(`/connections/${connection.id}`, { key, model }, "PUT");
      setKey("");
      await refresh();
      setMessage("Connection saved locally. No provider request was made.");
    } catch (error) {
      setError((error as Error).message);
    } finally {
      setBusy(false);
    }
  };
  return (
    <form onSubmit={submit} className={form.form}>
      <span className={styles.tag}>
        {connection.configured
          ? `Configured · ${connection.source}`
          : "Not configured"}
      </span>
      <h2>{connection.name}</h2>
      <label>
        API key
        <input
          disabled={busy}
          type="password"
          autoComplete="new-password"
          spellCheck={false}
          value={key}
          onChange={(e) => setKey(e.target.value)}
          placeholder={
            connection.configured
              ? "Leave blank to keep the existing key"
              : "Enter your provider API key"
          }
        />
      </label>
      <label>
        Default model ID
        <input
          disabled={busy}
          value={model}
          onChange={(e) => setModel(e.target.value)}
          placeholder="A model available to your provider account"
          spellCheck={false}
        />
      </label>
      <p className={styles.secondary}>
        You can also configure <code>{connection.environment}</code> in the
        server environment. Keys are stored in the local workspace with
        restricted file permissions, and are excluded from workflow JSON and
        browser drafts.
      </p>
      <div className={styles.actions}>
        <button className={styles.primary} disabled={busy} type="submit">
          {busy ? "Saving…" : "Save connection"}
        </button>
        <button
          className={styles.secondaryButton}
          disabled={busy}
          type="button"
          onClick={async () => {
            setBusy(true);
            setMessage("");
            setError("");
            try {
              await api(`/connections/${connection.id}`, undefined, "DELETE");
              setKey("");
              await refresh();
              setMessage(
                "Local connection removed. Environment credentials, if set, remain available.",
              );
            } catch (error) {
              setError((error as Error).message);
            } finally {
              setBusy(false);
            }
          }}
        >
          Remove local connection
        </button>
      </div>
      {message && <p role="status">{message}</p>}
      {error && <p role="alert">{error}</p>}
    </form>
  );
}
export default function ConnectionsPage() {
  const {
    data: connections,
    error,
    loading,
    refresh,
  } = useResource<Connection[]>("/connections");
  return (
    <main className={styles.page}>
      <section className={styles.intro}>
        <span className={styles.eyebrow}>SETTINGS</span>
        <h1>Settings</h1>
        <p>
          Check your local installation and runtime readiness, or configure
          optional cloud planners. Provider calls happen when your workflow runs
          a planner node.
        </p>
      </section>
      <SystemCheckPanel />
      <IntegrationsPanel />
      <h2>Planner connections</h2>
      {error && (
        <div role="alert">
          <p>{error}</p>
          <button
            className={styles.secondaryButton}
            onClick={() => void refresh().catch(() => {})}
          >
            Retry loading connections
          </button>
        </div>
      )}
      {loading && <p role="status">Loading connections…</p>}
      <div className={styles.helpGrid}>
        {connections?.map((connection) => (
          <ConnectionForm
            key={connection.id}
            connection={connection}
            refresh={refresh}
          />
        ))}
      </div>
    </main>
  );
}
