"use client";

import { useEffect, useRef, useState } from "react";
import {
  Search,
  X,
  Bot,
  Boxes,
  Camera,
  ArrowRight,
  ExternalLink,
} from "lucide-react";
import type { Catalog, Preset } from "./types";
import styles from "./library.module.css";

const ROBOT_NAMES: Record<string, string> = {
  Panda: "Franka Panda",
  panda: "Franka Panda",
  xarm6_robotiq: "xArm6 + Robotiq",
  fetch: "Fetch",
  so100: "SO100",
  widowxai: "WidowX AI",
};
const robotNames = (scene: Preset) =>
  ((scene.config.robots as string[] | undefined) ?? []).map(
    (value) => ROBOT_NAMES[value] ?? value,
  );
function Thumbnail({ scene }: { scene: Preset }) {
  const [failed, setFailed] = useState(false);
  return (
    <div className={styles.thumbnail}>
      {failed ||
      (scene.config.backend === "gymnasium" &&
        !Object.keys(
          ((scene.config.kwargs ?? {}) as Record<string, unknown>).image_keys ??
            {},
        ).length &&
        !((scene.config.kwargs ?? {}) as Record<string, unknown>)
          .render_camera) ? (
        <Camera size={32} />
      ) : (
        <img
          loading="lazy"
          src={`/api/workbench/previews/${scene.id}`}
          alt={`${robotNames(scene).join(" + ")} in ${scene.name}`}
          onError={() => setFailed(true)}
        />
      )}
    </div>
  );
}

export default function SceneLibrary({
  catalog,
  onSelect,
  onChooseTemplate,
  onClose,
  selectionDisabled = false,
}: {
  catalog: Catalog;
  onSelect: (preset: string) => void;
  onChooseTemplate: (preset: string) => void;
  onClose: () => void;
  selectionDisabled?: boolean;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [tab, setTab] = useState<"scenes" | "robots" | "assets">("scenes");
  const [search, setSearch] = useState("");
  const [backend, setBackend] = useState("");
  const [robot, setRobot] = useState("");
  const [asset, setAsset] = useState("");
  const [policySupport, setPolicySupport] = useState("");
  const scenes = catalog.presets;
  const robots = [...new Set(scenes.flatMap(robotNames))].sort();
  const query = search.trim().toLowerCase();
  const matches = (value: unknown) =>
    JSON.stringify(value).toLowerCase().includes(query);
  const filtered = scenes.filter(
    (s) =>
      (!backend || s.config.backend === backend) &&
      (!robot || robotNames(s).includes(robot)) &&
      (!asset || s.assets.includes(asset)) &&
      (!policySupport ||
        (policySupport === "packaged"
          ? !!s.compatible_policy_recipes?.length
          : s.compatible_policy_recipes?.length === 0)) &&
      matches([
        s.name,
        s.description,
        s.category,
        s.config.robots,
        s.config.backend,
        s.assets,
      ]),
  );
  useEffect(() => {
    const element = dialog.current;
    element?.showModal();
    return () => element?.close();
  }, []);
  const explore = (value: { robot?: string; asset?: string }) => {
    setSearch("");
    setRobot(value.robot ?? "");
    setAsset(value.asset ?? "");
    setTab("scenes");
  };
  return (
    <dialog
      ref={dialog}
      className={styles.library}
      onCancel={onClose}
      onClick={(e) => {
        if (e.target === dialog.current) onClose();
      }}
      aria-label="Robot and asset library"
    >
      <header>
        <div>
          <span>SIMULATION LIBRARY</span>
          <h2>Robots, objects & environments</h2>
          <p>
            {robots.length} robot types · {scenes.length} starter scenes ·{" "}
            {catalog.assets.length} asset groups
          </p>
        </div>
        <button onClick={onClose} aria-label="Close simulation library">
          <X size={19} />
        </button>
      </header>
      <div className={styles.navigation}>
        <div role="tablist" aria-label="Library categories">
          {(
            [
              ["scenes", "Scenes", Camera],
              ["robots", "Robots", Bot],
              ["assets", "Assets", Boxes],
            ] as const
          ).map(([value, label, Icon]) => (
            <button
              key={value}
              role="tab"
              aria-selected={tab === value}
              onClick={() => setTab(value)}
            >
              <Icon size={15} />
              {label}
            </button>
          ))}
        </div>
        <label className={styles.search}>
          <Search size={16} />
          <input
            aria-label="Search simulation library"
            placeholder="Search robots, tasks, objects…"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
        </label>
      </div>
      {selectionDisabled && (
        <p className={styles.note} role="status">
          A run is active. You can browse the library; finish or cancel the run
          before changing its scene.
        </p>
      )}
      <div className={styles.filters}>
        <select
          aria-label="Library simulator"
          value={backend}
          onChange={(e) => setBackend(e.target.value)}
        >
          <option value="">All simulators</option>
          {[...new Set(scenes.map((s) => String(s.config.backend)))]
            .sort()
            .map((b) => (
              <option key={b}>{b}</option>
            ))}
        </select>
        {tab === "scenes" && (
          <>
            <select
              aria-label="Library robot"
              value={robot}
              onChange={(e) => setRobot(e.target.value)}
            >
              <option value="">All robots</option>
              {robots.map((r) => (
                <option key={r}>{r}</option>
              ))}
            </select>
            <select
              aria-label="Library policy support"
              value={policySupport}
              onChange={(e) => setPolicySupport(e.target.value)}
            >
              <option value="">All policy support</option>
              <option value="packaged">Packaged trained policy recipes</option>
              <option value="custom">Bring your own policy</option>
            </select>
            <select
              aria-label="Library asset"
              value={asset}
              onChange={(e) => setAsset(e.target.value)}
            >
              <option value="">All assets</option>
              {catalog.assets.map((a) => (
                <option key={a.id} value={a.id}>
                  {a.name}
                </option>
              ))}
            </select>
          </>
        )}
        <button
          onClick={() => {
            setBackend("");
            setRobot("");
            setAsset("");
            setPolicySupport("");
            setSearch("");
          }}
        >
          Clear filters
        </button>
      </div>
      <div
        className={styles.content}
        role="tabpanel"
        aria-label={`${tab} library`}
      >
        {tab === "scenes" && (
          <>
            <p className={styles.count}>
              {filtered.length} scenes · selecting a scene does not download
              assets
            </p>
            <div className={styles.grid}>
              {filtered.map((s) => (
                <article key={s.id} className={styles.card}>
                  <Thumbnail scene={s} />
                  <div className={styles.cardBody}>
                    <small>
                      {s.category} · {String(s.config.backend)}
                    </small>
                    <h3>{s.name}</h3>
                    <p>{s.description}</p>
                    {s.compatible_policy_recipes && (
                      <p className={styles.requirements}>
                        {s.compatible_policy_recipes.length
                          ? `${s.compatible_policy_recipes.length} packaged trained policy recipe(s). Adapter compatibility does not guarantee task success.`
                          : "Bring your own policy. Packaged starters check movement and recording only."}
                      </p>
                    )}
                    <div className={styles.tags}>
                      {s.assets.map((id) => (
                        <span key={id}>
                          {catalog.assets.find((a) => a.id === id)?.name ?? id}
                        </span>
                      ))}
                    </div>
                    <p className={styles.requirements}>{s.requirements}</p>
                    <button
                      onClick={() => onChooseTemplate(s.id)}
                      disabled={selectionDisabled}
                      aria-label={`Choose compatible template for ${s.name}`}
                    >
                      Choose compatible template
                    </button>
                    <button
                      onClick={() => {
                        onSelect(s.id);
                        onClose();
                      }}
                      className={styles.secondaryButton}
                      aria-label={`Use scene ${s.name}`}
                      disabled={selectionDisabled}
                    >
                      Use scene <ArrowRight size={14} />
                    </button>
                  </div>
                </article>
              ))}
            </div>
            {!filtered.length && (
              <p className={styles.empty}>
                No matching scenes. Clear a filter or search for another robot
                or object.
              </p>
            )}
          </>
        )}
        {tab === "robots" && (
          <div className={styles.grid}>
            {robots
              .filter((r) => matches(r))
              .map((r) => {
                const related = scenes.filter(
                  (s) =>
                    robotNames(s).includes(r) &&
                    (!backend || s.config.backend === backend),
                );
                if (!related.length) return null;
                return (
                  <article key={r} className={styles.card}>
                    <Thumbnail scene={related[0]} />
                    <div className={styles.cardBody}>
                      <small>
                        {[...new Set(related.map((s) => s.category))].join(
                          " · ",
                        )}
                      </small>
                      <h3>{r}</h3>
                      <p>
                        {related.length} starter scenes with native controller
                        and camera contracts.
                      </p>
                      <button
                        onClick={() => explore({ robot: r })}
                        aria-label={`Explore robot ${r}`}
                      >
                        Explore scenes <ArrowRight size={14} />
                      </button>
                    </div>
                  </article>
                );
              })}
          </div>
        )}
        {tab === "assets" && (
          <div className={styles.grid}>
            {catalog.assets
              .filter(
                (a) => (!backend || a.backends.includes(backend)) && matches(a),
              )
              .map((a) => {
                const related = scenes.find((s) => s.assets.includes(a.id));
                return (
                  <article key={a.id} className={styles.card}>
                    {related && <Thumbnail scene={related} />}
                    <div className={styles.cardBody}>
                      <small>{a.kind}</small>
                      <h3>{a.name}</h3>
                      <p>
                        {a.source}. {a.download}.
                      </p>
                      <p>{a.note}</p>
                      <a href={a.url} target="_blank" rel="noreferrer">
                        Asset source <ExternalLink size={12} />
                      </a>
                      <button
                        onClick={() => explore({ asset: a.id })}
                        aria-label={`Explore asset ${a.name}`}
                      >
                        Explore scenes <ArrowRight size={14} />
                      </button>
                    </div>
                  </article>
                );
              })}
          </div>
        )}
      </div>
      <footer>
        Reset & preview prepares the selected native simulator and assets
        locally. A learned policy needs a matching robot and action adapter.
      </footer>
    </dialog>
  );
}
