"use client";

import { useEffect } from "react";
import RunStarterButton from "./RunStarterButton";
import ActivityList from "./ActivityList";
import ActivityOverview from "./ActivityOverview";
import SourceBadge, { SourceLegend } from "./SourceBadge";
import styles from "./application.module.css";
import flow from "./flow.module.css";

export default function StartPage() {
  useEffect(() => {
    const url = new URL(location.href);
    if (
      ["job", "template", "preset", "draft", "policy", "package"].some((key) =>
        url.searchParams.has(key),
      ) ||
      ["#library", "#runs"].includes(url.hash)
    )
      location.replace("/workbench/" + url.search + url.hash);
  }, []);
  return (
    <main className={styles.page}>
      <section className={styles.intro}>
        <span className={styles.eyebrow}>ROBOGOGOGO</span>
        <h1>Run a robot. See what happens.</h1>
        <p>
          Start with a trained policy, watch it act in simulation, then replay
          the result or begin your own experiment.
        </p>
      </section>
      <ActivityOverview />
      <section className={flow.welcome} aria-label="Recommended first run">
        <div className={flow.welcomeContent}>
          <SourceBadge origin="published">
            Starter setup · pretrained policy
          </SourceBadge>
          <span className={styles.tag}>
            Recommended first run · CPU · no GPU needed
          </span>
          <h2>Let Panda push a block to its target.</h2>
          <p>
            The robot, environment and pretrained policy are already paired.
            Start a live simulation with one click.
          </p>
          <RunStarterButton />
          <p className={flow.note}>
            First use installs the simulator and downloads the policy. Progress
            appears while setup runs; the camera follows when it is ready.
          </p>
        </div>
        <img
          src="/examples/panda-push.jpg"
          alt="Panda robot pushing a block toward its target in simulation"
        />
      </section>
      <section className={styles.section} aria-label="Other ways to start">
        <div className={`${styles.grid} ${styles.twoColumns}`}>
          <article className={styles.card}>
            <div className={styles.cardContent}>
              <h2>Learn through interaction</h2>
              <p>
                Choose a robot task and train by trying actions. Follow
                progress, stop and resume, then evaluate the saved policy.
              </p>
              <a href="/train/" className={styles.secondaryButton}>
                Start training
              </a>
            </div>
          </article>
          <article className={styles.card}>
            <div className={styles.cardContent}>
              <h2>Explore before you run</h2>
              <p>
                Replay a recorded robot episode without installing a simulator,
                or browse other live examples.
              </p>
              <a
                href="/simulate/?template=vla-demo"
                className={styles.secondaryButton}
              >
                Watch a recording
              </a>
              <a href="/examples/">Browse examples</a>
            </div>
          </article>
        </div>
      </section>
      <section className={styles.section}>
        <h2>Continue your work</h2>
        <SourceLegend />
        <ActivityList compact />
      </section>
    </main>
  );
}
