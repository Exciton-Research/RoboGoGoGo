"use client";

import { useState, type ReactNode } from "react";
import { usePathname } from "next/navigation";
import { useAppRuntime } from "./AppRuntime";
import { TOOLS, type Feature } from "./navigation";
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

export default function RuntimeGate({
  feature,
  children,
}: {
  feature: Feature;
  children: ReactNode;
}) {
  const { info, error, retry } = useAppRuntime();
  const pathname = usePathname();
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
  if (info.features.includes(feature)) return <>{children}</>;
  const tool = TOOLS[feature];
  return (
    <main className={styles.page}>
      <a className={styles.breadcrumb} href="/examples/">
        Examples & optional tools
      </a>
      <section className={styles.intro}>
        <span className={styles.eyebrow}>
          {feature === "workbench" ? "MAIN APPLICATION" : "OPTIONAL TOOL"}
        </span>
        <h1>{tool.title}</h1>
        <p>{tool.description}</p>
      </section>
      <section className={styles.setup}>
        <h2>Start this tool locally</h2>
        <p>
          {info.service === feature
            ? "This service is running, but its optional native packages are missing. Install them in your Python virtual environment, then restart this service."
            : `You are connected to ${info.label}. This tool runs in its own local service. Run these commands in your Python virtual environment, then open its address below.`}
        </p>
        <CopyCommands commands={tool.commands} />
        <a
          className={styles.primary}
          href={
            info.service === feature
              ? pathname
              : `http://127.0.0.1:${tool.port}${pathname === "/" ? tool.path : pathname}`
          }
        >
          Open {tool.title}
        </a>
        <p className={styles.secondary}>
          Default port {tool.port}. The <code>--port</code> option lets you
          choose another port. No Node.js build is required.
        </p>
      </section>
    </main>
  );
}
