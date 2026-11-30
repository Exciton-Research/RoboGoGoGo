"use client";

import { useEffect, useRef, useState } from "react";
import { X } from "lucide-react";
import { api } from "./client";
import type { Graph, Parameters } from "./types";
import styles from "./library.module.css";

type Option = {
  id: string;
  graph: Graph;
  requirements: string;
  behavior: string;
  reason: string;
  recommended: boolean;
  category: string;
};
type Result = {
  environment: Parameters;
  goal: string;
  has_native_policy: boolean;
  alternatives?: (Option & {
    robots: string[];
    changes_environment: boolean;
  })[];
  options: Option[];
  basis: string;
};
export default function EnvironmentTemplates({
  parameters,
  goal,
  onSelect,
  onClose,
}: {
  parameters: Parameters;
  goal?: string;
  onSelect: (graph: Graph) => void;
  onClose: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [result, setResult] = useState<Result | null>(null),
    [error, setError] = useState("");
  useEffect(() => {
    const element = dialog.current;
    element?.showModal();
    return () => element?.close();
  }, []);
  useEffect(() => {
    let live = true;
    void api<Result>("/recommendations", { parameters, goal })
      .then((value) => {
        if (live) setResult(value);
      })
      .catch((error) => {
        if (live) setError(error.message);
      });
    return () => {
      live = false;
    };
  }, [parameters, goal]);
  return (
    <dialog
      ref={dialog}
      className={styles.library}
      aria-label="Compatible environment templates"
      onCancel={onClose}
      onClick={(e) => {
        if (e.target === dialog.current) onClose();
      }}
    >
      <header>
        <div>
          <span>ENVIRONMENT TEMPLATES</span>
          <h2>Choose a compatible setup.</h2>
          {result && (
            <p>
              {(result.environment.robots as string[]).join(" + ") ||
                "Environment"}{" "}
              · {String(result.environment.backend)} ·{" "}
              {String(result.environment.task)}
            </p>
          )}
          {result && <p>Goal: {result.goal}</p>}
        </div>
        <button onClick={onClose} aria-label="Close compatible templates">
          <X size={19} />
        </button>
      </header>
      <div className={styles.content}>
        {error && <p role="alert">{error}</p>}
        {!result && !error && (
          <p role="status">Checking compatible templates…</p>
        )}
        {result && (
          <>
            <p className={styles.count}>
              Your robot, task, objects and goal are preserved. Selecting a
              setup loads the canvas; it does not start a run.
            </p>
            {!result.has_native_policy && (
              <p className={styles.note}>
                No verified learned-policy recipe is registered for this robot
                and task. Motion checks and random controls cannot follow the
                instruction above. Connect your own compatible policy, or choose
                a supported pairing from <a href="/models/">Models</a>.
              </p>
            )}
            <div className={styles.grid}>
              {result.options.map((option) => (
                <article
                  key={option.id}
                  className={styles.card}
                  data-template={option.id}
                >
                  <div className={styles.cardBody}>
                    <small>
                      {!result.has_native_policy && option.id === "policy"
                        ? "Movement check only"
                        : option.recommended
                          ? "Recommended setup"
                          : option.category === "experimental"
                            ? "Experimental transfer"
                            : "Compatible option"}
                    </small>
                    <h3>
                      {option.graph.name.slice(
                        option.graph.name.indexOf(" · ") + 3,
                      )}
                    </h3>
                    <p>{option.behavior}</p>
                    <p>{option.reason}</p>
                    <p className={styles.requirements}>{option.requirements}</p>
                    <button
                      onClick={() => onSelect(option.graph)}
                      aria-label={`Use ${option.id} for this environment`}
                    >
                      Use this setup
                    </button>
                  </div>
                </article>
              ))}
            </div>
            {!!result.alternatives?.length && (
              <section aria-label="Trained examples for this task">
                <h3>Try a trained policy for this task</h3>
                {result.alternatives.map((option) => (
                  <article className={styles.card} key={option.id}>
                    <div className={styles.cardBody}>
                      <h3>{option.graph.name}</h3>
                      <p>{option.behavior}</p>
                      <p>
                        Selecting this example switches to{" "}
                        {option.robots.join(" + ")} and its trained
                        task/environment profile.
                      </p>
                      <button onClick={() => onSelect(option.graph)}>
                        Switch to {option.robots.join(" + ")} trained example
                      </button>
                    </div>
                  </article>
                ))}
              </section>
            )}
            <p className={styles.count}>{result.basis}</p>
          </>
        )}
      </div>
    </dialog>
  );
}
