"use client";

import { useEffect, useState } from "react";
import { api } from "./client";
import styles from "./scene.module.css";

type Evidence = {
  evaluation_scope?: { label: string };
  findings?: { category: string; message: string; frame: number | null }[];
  limit?: string;
  error?: string;
  diagnostic?: { hint: string };
};
export default function RunEvidence({
  job,
  path,
  status,
  onSeek,
}: {
  job: string;
  path?: string;
  status?: string;
  onSeek: (frame: number) => void;
}) {
  const [data, setData] = useState<Evidence | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    let live = true;
    setData(null);
    setError("");
    api<Evidence>(
      `/jobs/${job}/diagnostics${path ? `?path=${encodeURIComponent(path)}` : ""}`,
    )
      .then((v) => {
        if (live) setData(v);
      })
      .catch((e) => {
        if (live) setError(e.message);
      });
    return () => {
      live = false;
    };
  }, [job, path, status]);
  if (!data && !error) return null;
  return (
    <details className={styles.contract}>
      <summary>Run evidence and diagnostics</summary>
      {error && <p role="alert">{error}</p>}
      {data?.error && (
        <>
          <p>{data.diagnostic?.hint}</p>
          <pre>{data.error}</pre>
        </>
      )}
      {data?.evaluation_scope && <p>{data.evaluation_scope.label}</p>}
      {data?.findings?.map((f, i) => (
        <p key={i}>
          {f.message}
          {f.frame !== null && (
            <>
              {" "}
              <button onClick={() => onSeek(f.frame!)}>
                Show frame {f.frame}
              </button>
            </>
          )}
        </p>
      ))}
      <p>{data?.limit}</p>
    </details>
  );
}
