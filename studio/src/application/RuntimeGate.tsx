"use client";

import { useState, type ReactNode } from "react";
import { useAppRuntime } from "./AppRuntime";
import styles from "./application.module.css";

export function CopyCommands({ commands }: { commands: readonly string[] }) {
  const [message, setMessage] = useState("");
  return (
    <div className={styles.commands}>
      <pre>{commands.join("\n")}</pre>
      <button
        onClick={async () => {
          try {
            await navigator.clipboard.writeText(commands.join("\n"));
            setMessage("Copied");
          } catch {
            setMessage("Select and copy the commands above.");
          }
        }}
      >
        Copy commands
      </button>
      {message && <span role="status">{message}</span>}
    </div>
  );
}

export default function RuntimeGate({ children }: { children: ReactNode }) {
  const { info, error, retry } = useAppRuntime();
  if (error)
    return (
      <main className={styles.page}>
        <div className={styles.connection} role="alert">
          <h1>Connect to the local app</h1>
          <p>{error}</p>
          <button className={styles.primary} onClick={retry}>
            Retry connection
          </button>
          <a href="/help/">Open setup help</a>
        </div>
      </main>
    );
  if (!info)
    return (
      <main className={styles.page}>
        <p role="status">Connecting to the local app…</p>
      </main>
    );
  return <>{children}</>;
}
