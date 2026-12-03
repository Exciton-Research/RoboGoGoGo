"use client";

import { useEffect, useState } from "react";

import ImportPolicyPanel from "./ImportPolicyPanel";
import TrainedPoliciesPanel from "./TrainedPoliciesPanel";
import ModelReleasesPanel from "./ModelReleasesPanel";
import type { Catalog } from "../workbench/types";
import { useResource } from "./useResource";
import styles from "./application.module.css";
import SourceBadge from "./SourceBadge";
import catalogStyles from "./catalog.module.css";

export default function ModelsPage() {
  const [legacyTraining, setLegacyTraining] = useState(false);
  useEffect(() => {
    const training =
      new URL(location.href).searchParams.has("train") ||
      location.hash === "#online-training";
    setLegacyTraining(training);
    if (training) location.replace("/train/" + location.search);
  }, []);
  const {
    data: catalog,
    error,
    loading,
    refresh,
  } = useResource<Catalog>("/catalog");
  if (legacyTraining)
    return (
      <main className={styles.page}>
        <p role="status">Opening training…</p>
      </main>
    );
  return (
    <main className={styles.page}>
      <section className={styles.intro}>
        <span className={styles.eyebrow}>MODEL LIBRARY</span>
        <h1>Run your trained policies.</h1>
        <p>
          Choose a saved policy and run it with its matching robot and
          environment. You can also use a published model recipe or import
          another checkpoint.
        </p>
        <div className={styles.actions}>
          <a className={styles.primary} href="#trained-locally">
            Saved trained policies
          </a>
          <a className={styles.secondaryButton} href="#import-policy">
            Import another checkpoint
          </a>
        </div>
      </section>
      <TrainedPoliciesPanel />
      <h2>Published model recipes</h2>
      <p>
        These are supplied resources. Downloading or running one does not mean
        you trained it. Fresh runs appear in Runs.
      </p>
      {error && (
        <div role="alert">
          <p>{error}</p>
          <button
            className={styles.secondaryButton}
            onClick={() => void refresh().catch(() => {})}
          >
            Retry loading models
          </button>
        </div>
      )}
      {loading && <p role="status">Loading model recipes…</p>}
      <div className={`${styles.grid} ${styles.twoColumns}`}>
        {catalog?.models.map((model) => (
          <article key={model.id} className={styles.card}>
            <div className={styles.cardContent}>
              <SourceBadge origin="published" />
              <span className={styles.tag}>
                {model.family} · policy ·{" "}
                {["verified", "native-smoke-verified"].includes(model.status)
                  ? "Local trial verified"
                  : "Not locally verified"}
              </span>
              <h2>{model.name}</h2>
              <p>{model.description}</p>
              <dl className={catalogStyles.facts}>
                <dt>Environment</dt>
                <dd>
                  {model.environment_label ??
                    (model.suite === "libero_spatial"
                      ? "LIBERO Spatial"
                      : "LIBERO") + " · native Panda OSC"}
                </dd>
                <dt>Checkpoint download</dt>
                <dd>
                  Approximately {model.approximate_download_gb} GB;
                  runtime/backbone dependencies are additional
                </dd>
                <dt>GPU memory</dt>
                <dd>
                  {model.recommended_vram_gb
                    ? `Recommended ${model.recommended_vram_gb} GB free`
                    : "CPU; no GPU required"}
                </dd>
                <dt>Publisher license</dt>
                <dd>{model.license ?? "See model card"}</dd>
                <dt>Local evidence</dt>
                <dd>{model.validation}</dd>
              </dl>
              <div className={styles.actions}>
                <a
                  className={styles.primary}
                  href={`/workbench/?template=${model.id === "openvla-libero-spatial" ? "vla" : model.id}`}
                >
                  Use model workflow
                </a>
                <a
                  className={styles.secondaryButton}
                  href={model.url}
                  target="_blank"
                  rel="noreferrer"
                >
                  Model card
                </a>
              </div>
            </div>
          </article>
        ))}
      </div>
      <ModelReleasesPanel />
      {catalog && <ImportPolicyPanel catalog={catalog} />}
      <section className={styles.section}>
        <h2>Add a planner</h2>
        <p>
          Turn your goal into a bounded sequence of instructions for the
          connected policy. Plan transitions use simulation-step budgets. Camera
          sharing is off by default. Provider usage and the generated plan are
          saved with the run.
        </p>
        <div className={styles.actions}>
          <a
            className={styles.primary}
            href="/workbench/?template=planned-policy"
          >
            Manual plan workflow
          </a>
          <a
            className={styles.secondaryButton}
            href="/workbench/?template=planned-policy&planner=openai"
          >
            OpenAI planner
          </a>
          <a
            className={styles.secondaryButton}
            href="/workbench/?template=planned-policy&planner=anthropic"
          >
            Claude planner
          </a>
          <a className={styles.secondaryButton} href="/settings/">
            Connections
          </a>
        </div>
      </section>
      <section className={styles.section}>
        <h2>Test transfer beyond the training environment</h2>
        <p>
          The experimental robosuite workflow uses a LIBERO-trained SmolVLA
          checkpoint with a declared fixed-Panda, world-frame OSC and EEF-state
          adapter. It tests transfer; it does not imply that matching
          input/action dimensions establishes general-purpose behavior.
        </p>
        <a
          className={styles.secondaryButton}
          href="/workbench/?template=smolvla-transfer"
        >
          Open experimental transfer workflow
        </a>
      </section>
      <section className={styles.section}>
        <h2>Bring your own policy</h2>
        <p>
          The Robot policy node accepts Python factories, compatible LeRobot
          checkpoints and local model processes. An action-producing WMA can use
          that same process contract. Predictive world models require a planner
          or action head; they are not interchangeable with a robot controller.
        </p>
        <div className={styles.actions}>
          <a
            className={styles.secondaryButton}
            href="/workbench/?template=policy"
          >
            Custom policy workflow
          </a>
          <a className={styles.secondaryButton} href="/compare/">
            Compare fresh runs
          </a>
        </div>
      </section>
    </main>
  );
}
