"use client";

import { useAppRuntime } from "./AppRuntime";
import { TOOLS } from "./navigation";
import styles from "./application.module.css";

const examples = [
  {
    id: "vla-demo",
    title: "Watch a pretrained VLA",
    tag: "Recorded example · no GPU needed",
    image: "openvla",
    description:
      "Replay a real OpenVLA episode with native scene and wrist cameras, robot state and actions. This example is a recording.",
    action: "Open recorded example",
  },
  {
    id: "policy",
    title: "Check a robot's movement",
    tag: "Live simulation · scripted control",
    image: "dual-arm",
    description:
      "Choose a robot and environment, then run a motion check. Connect your own compatible Python or LeRobot policy to attempt a language goal.",
    action: "Open motion workflow",
  },
  {
    id: "vla",
    title: "Run OpenVLA locally",
    tag: "Live model · compatible GPU required",
    image: "openvla",
    description:
      "Load the published LIBERO Spatial checkpoint, edit the goal and run new inference in the native Panda scene. The model and simulator install locally.",
    action: "Open VLA workflow",
  },
  {
    id: "dataset",
    title: "Collect a dataset",
    tag: "Recording · LeRobot export",
    image: "xarm",
    description:
      "Connect simulation, episode recording and dataset export. The starter uses random controls; choose your policy to collect useful demonstrations.",
    action: "Open collection workflow",
  },
];

export default function ExamplesPage() {
  const { info } = useAppRuntime();
  return (
    <main className={styles.page}>
      <section className={styles.intro}>
        <span className={styles.eyebrow}>EXAMPLES & OPTIONAL TOOLS</span>
        <h1>Choose a starting point.</h1>
        <p>
          The workflow workbench is the main application. Start with a
          recording, test robot movement, run a compatible model or collect your
          own data.
        </p>
      </section>
      <section aria-label="Workbench examples">
        <div className={`${styles.grid} ${styles.twoColumns}`}>
          {examples.map((example) => (
            <article className={styles.card} key={example.id}>
              <img
                src={`/examples/${example.image}.jpg`}
                alt={`${example.image === "openvla" ? "Panda in LIBERO Spatial" : example.image === "dual-arm" ? "Two arms in a native lifting scene" : "xArm6 in a native cube scene"}`}
              />
              <div className={styles.cardContent}>
                <span className={styles.tag}>{example.tag}</span>
                <h2>{example.title}</h2>
                <p>{example.description}</p>
                <a
                  className={styles.primary}
                  href={`/workbench/?template=${example.id}`}
                >
                  {example.action}
                </a>
              </div>
            </article>
          ))}
        </div>
      </section>
      <section className={styles.section} aria-label="Standalone examples">
        <h2>Standalone examples</h2>
        <p>
          These tools have their own local services. Their pages show setup
          instructions when they are not available in the service you are using.
        </p>
        <div className={`${styles.grid} ${styles.twoColumns}`}>
          {(["panda", "prototype"] as const).map((feature) => (
            <article className={styles.card} key={feature}>
              <div className={styles.cardContent}>
                <span className={styles.tag}>
                  {info?.features.includes(feature)
                    ? "Available in this service"
                    : "Optional local service"}
                </span>
                <h3>{TOOLS[feature].title}</h3>
                <p>{TOOLS[feature].description}</p>
                <a
                  className={styles.secondaryButton}
                  href={TOOLS[feature].path}
                >
                  {feature === "panda"
                    ? "Open Panda example"
                    : "Open prototype tools"}
                </a>
              </div>
            </article>
          ))}
        </div>
      </section>
    </main>
  );
}
