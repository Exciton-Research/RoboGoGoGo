"use client";

import { useState } from "react";
import { useResource } from "./useResource";
import styles from "./application.module.css";
import simStyles from "./simulators.module.css";

type Simulator = {
  id: string;
  name: string;
  description: string;
  source: string;
  requirements: string;
  setup_state: string;
  scenes: {
    id: string;
    name: string;
    task: string;
    robots: string[];
    category: string;
    preview_available: boolean;
  }[];
};

const categories = [
  ["all", "All robot scenes"],
  ["arms", "Robot arms"],
  ["dexterity", "Hands and dexterity"],
  ["mobile-manipulation", "Mobile manipulation"],
] as const;

function SimulatorCard({ simulator }: { simulator: Simulator }) {
  const [selected, setSelected] = useState(simulator.scenes[0]?.id ?? "");
  const scene =
    simulator.scenes.find((scene) => scene.id === selected) ??
    simulator.scenes[0];
  return (
    <article className={styles.card} aria-label={simulator.name}>
      {scene?.preview_available && (
        <div className={simStyles.preview}>
          <img
            src={`/api/workbench/previews/${scene.id}`}
            alt={`${scene.name} native camera`}
          />
        </div>
      )}
      <div className={styles.cardContent}>
        <span className={styles.tag}>
          {simulator.setup_state === "setup_recorded"
            ? "Runtime setup recorded"
            : "Setup on first run"}
        </span>
        <h2>{simulator.name}</h2>
        <p>{simulator.description}</p>
        <p>{simulator.requirements}</p>
        <label>
          Native scene · {simulator.scenes.length} shown
          <select
            aria-label={`${simulator.name} scene`}
            className={simStyles.field}
            value={scene?.id ?? ""}
            onChange={(event) => setSelected(event.target.value)}
          >
            {simulator.scenes.map((scene) => (
              <option key={scene.id} value={scene.id}>
                {scene.name}
              </option>
            ))}
          </select>
        </label>
        {scene && (
          <p>
            {categories.find(([key]) => key === scene.category)?.[1]} ·{" "}
            {scene.robots.join(" + ")} · {scene.task}
          </p>
        )}
        <div className={styles.actions}>
          {scene && (
            <a
              className={styles.primary}
              href={`/workbench/?preset=${encodeURIComponent(scene.id)}`}
            >
              Open {simulator.name} scene
            </a>
          )}
          {scene && ["robosuite", "gym-robotics"].includes(simulator.id) && (
            <a
              className={styles.secondaryButton}
              href={`/models/?train=${encodeURIComponent(scene.id)}#online-training`}
            >
              Train through interaction
            </a>
          )}
          <a
            className={styles.secondaryButton}
            href={simulator.source}
            target="_blank"
            rel="noreferrer"
          >
            Upstream project
          </a>
        </div>
      </div>
    </article>
  );
}

export default function SimulatorsPage() {
  const { data, error, loading, refresh } = useResource<{
    simulators: Simulator[];
  }>("/simulators");
  const [search, setSearch] = useState("");
  const [category, setCategory] = useState("arms");
  const terms = search.toLowerCase().trim().split(/\s+/).filter(Boolean);
  const simulators = (data?.simulators ?? [])
    .map((simulator) => ({
      ...simulator,
      scenes: simulator.scenes.filter((scene) => {
        if (category !== "all" && scene.category !== category) return false;
        const text = [
          simulator.id,
          simulator.name,
          scene.id,
          scene.name,
          scene.task,
          ...scene.robots,
          categories.find(([key]) => key === scene.category)?.[1] ?? "",
        ]
          .join(" ")
          .toLowerCase();
        return terms.every((term) => text.includes(term));
      }),
    }))
    .filter((simulator) => simulator.scenes.length > 0);
  const sceneCount = simulators.reduce(
    (count, simulator) => count + simulator.scenes.length,
    0,
  );
  return (
    <main className={styles.page}>
      <section className={styles.intro}>
        <span className={styles.eyebrow}>ROBOT SIMULATION</span>
        <h1>Choose your simulator.</h1>
        <p>
          Load a native robot scene, run controls and inspect real camera/state
          recordings in the workbench. Each simulator keeps its own runtime and
          controller contract.
        </p>
        <p>
          Scene availability does not supply a task-solving policy. Start with a
          motion check, or connect a policy that matches the robot and controls.
        </p>
      </section>
      <label>
        Robot category
        <select
          aria-label="Robot category"
          className={simStyles.field}
          value={category}
          onChange={(event) => setCategory(event.target.value)}
        >
          {categories.map(([value, label]) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </select>
      </label>
      <label>
        Search simulators and scenes
        <input
          className={simStyles.field}
          type="search"
          value={search}
          onChange={(event) => setSearch(event.target.value)}
        />
      </label>
      {loading && <p role="status">Loading simulators…</p>}
      {error && (
        <div role="alert">
          <p>{error}</p>
          <button onClick={() => void refresh().catch(() => {})}>Retry</button>
        </div>
      )}
      {data && (
        <p role="status" aria-live="polite">
          {simulators.length} {simulators.length === 1 ? "backend" : "backends"}{" "}
          · {sceneCount}{" "}
          {terms.length || category !== "all" ? "matching" : "configured"}{" "}
          {sceneCount === 1 ? "scene" : "scenes"}
        </p>
      )}
      {data && !terms.length && (
        <p>
          Choose robot arms, dexterous hands or mobile manipulation.
          Task-solving policies are listed separately from simulator
          availability.
        </p>
      )}
      <div className={`${styles.grid} ${styles.twoColumns}`}>
        {simulators.map((simulator) => (
          <SimulatorCard key={simulator.id} simulator={simulator} />
        ))}
      </div>
      {data && !simulators.length && <p>No simulators match your search.</p>}
    </main>
  );
}
