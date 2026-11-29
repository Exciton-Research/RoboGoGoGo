"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from "react";
import type { AppInfo } from "./navigation";

type Runtime = {
  info: AppInfo | null;
  error: string;
  activeRuns: number | null;
  retry: () => void;
};
const Context = createContext<Runtime | null>(null);

export function AppRuntimeProvider({ children }: { children: ReactNode }) {
  const [info, setInfo] = useState<AppInfo | null>(null);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [activeRuns, setActiveRuns] = useState<number | null>(null);
  const retry = useCallback(() => setAttempt((value) => value + 1), []);
  useEffect(() => {
    const controller = new AbortController();
    setError("");
    fetch("/api/app", { cache: "no-store", signal: controller.signal })
      .then(async (response) => {
        if (!response.ok)
          throw new Error(
            "The local app could not be reached. Restart the updated launcher and retry.",
          );
        const value = (await response.json()) as AppInfo;
        if (!Array.isArray(value.features))
          throw new Error(
            "Restart the updated launcher to load the app navigation.",
          );
        if (!controller.signal.aborted) setInfo(value);
      })
      .catch((failure) => {
        if (!controller.signal.aborted) setError((failure as Error).message);
      });
    return () => controller.abort();
  }, [attempt]);
  useEffect(() => {
    if (!info?.features.includes("workbench")) {
      setActiveRuns(null);
      return;
    }
    const controller = new AbortController();
    const refresh = async () => {
      try {
        const response = await fetch("/api/workbench/jobs", {
          cache: "no-store",
          signal: controller.signal,
        });
        if (!response.ok) {
          setActiveRuns(null);
          return;
        }
        const jobs = (await response.json()) as { status: string }[];
        if (!controller.signal.aborted)
          setActiveRuns(
            jobs.filter((job) => ["running", "queued"].includes(job.status))
              .length,
          );
      } catch {
        if (!controller.signal.aborted) setActiveRuns(null);
        /* The workbench itself reports connection errors. */
      }
    };
    void refresh();
    const timer = setInterval(refresh, 4000);
    return () => {
      controller.abort();
      clearInterval(timer);
    };
  }, [info]);
  return (
    <Context.Provider value={{ info, error, activeRuns, retry }}>
      {children}
    </Context.Provider>
  );
}

export function useAppRuntime() {
  const value = useContext(Context);
  if (!value) throw new Error("Application runtime provider is missing");
  return value;
}
