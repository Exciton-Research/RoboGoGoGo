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
export type ActivitySummary = Record<
  "workflows" | "training",
  {
    total: number;
    statuses: Record<string, number>;
    active: { id: string; status: string; name?: string }[];
  }
>;

type Runtime = {
  info: AppInfo | null;
  error: string;
  activeRuns: number | null;
  activity: ActivitySummary | null;
  retry: () => void;
};
const Context = createContext<Runtime | null>(null);

export function AppRuntimeProvider({ children }: { children: ReactNode }) {
  const [info, setInfo] = useState<AppInfo | null>(null);
  const [error, setError] = useState("");
  const [attempt, setAttempt] = useState(0);
  const [activity, setActivity] = useState<ActivitySummary | null>(null);
  const activeRuns = activity
    ? activity.workflows.active.length + activity.training.active.length
    : null;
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
      setActivity(null);
      return;
    }
    const controller = new AbortController();
    let fetching = false;
    const refresh = async () => {
      if (fetching) return;
      fetching = true;
      try {
        const response = await fetch("/api/workbench/activity", {
          cache: "no-store",
          signal: controller.signal,
        });
        if (!response.ok) {
          setActivity(null);
          return;
        }
        const value = (await response.json()) as ActivitySummary;
        if (!controller.signal.aborted) setActivity(value);
      } catch {
        if (!controller.signal.aborted) setActivity(null);
        /* Unknown counts must not appear as zero active runs. */
      } finally {
        fetching = false;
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
    <Context.Provider value={{ info, error, activeRuns, activity, retry }}>
      {children}
    </Context.Provider>
  );
}

export function useAppRuntime() {
  const value = useContext(Context);
  if (!value) throw new Error("Application runtime provider is missing");
  return value;
}
