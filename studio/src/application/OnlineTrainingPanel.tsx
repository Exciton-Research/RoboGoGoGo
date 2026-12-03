"use client";

import { useEffect, useState } from "react";
import type { Preset } from "../workbench/types";
import TrainingSetup from "./TrainingSetup";
import TrainingRun from "./TrainingRun";

export default function OnlineTrainingPanel({
  presets,
}: {
  presets: Preset[];
}) {
  const [search, setSearch] = useState<string | null>(null);
  useEffect(() => {
    const sync = () => setSearch(location.search);
    sync();
    window.addEventListener("popstate", sync);
    return () => window.removeEventListener("popstate", sync);
  }, []);
  if (search === null) return <p role="status">Opening training…</p>;
  const run = new URLSearchParams(search).get("run");
  if (run) return <TrainingRun key={run} identity={run} presets={presets} />;
  return (
    <TrainingSetup
      presets={presets}
      search={search}
      navigate={(url, replace = false) => {
        history[replace ? "replaceState" : "pushState"](null, "", url);
        setSearch(new URL(url, location.href).search);
      }}
    />
  );
}
