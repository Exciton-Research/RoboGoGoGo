"use client";

import styles from "./application.module.css";
import SourceBadge from "./SourceBadge";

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
    id: "diffusion-toolhang",
    title: "Run a trained assembly policy",
    tag: "Live CPU policy · full simulator state",
    image: "toolhang",
    description:
      "Use the published Diffusion Policy with its Panda ToolHang environment. This task-specific policy uses object poses and assembly flags; it does not interpret goal text. The 400-step starter uses a selected test seed; other starts can need the published 700-step budget.",
    action: "Open ToolHang policy",
  },
  {
    id: "sb3-panda-pick-place",
    title: "Run a learned pick-and-place policy",
    tag: "Live CPU policy · numeric goal",
    image: "panda-pick-place",
    description:
      "Use a released RL Zoo TQC actor with its Panda-Gym robot, numeric target and time-feature contract. Camera frames are recorded for inspection; the policy uses simulator state and does not interpret goal text.",
    action: "Open Panda pick-and-place",
  },
  {
    id: "sb3-panda-push",
    title: "Run a learned pushing policy",
    tag: "Live CPU policy · numeric goal",
    image: "panda-push",
    description:
      "Run the pretrained RL Zoo pushing actor with its declared Panda controller. First setup prepares an isolated CPU runtime and an 11 MB policy source; no GPU is required.",
    action: "Open Panda pushing",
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
    title: "Run a VLA locally",
    tag: "Live model · compatible GPU required",
    image: "openvla",
    description:
      "Choose OpenVLA, SmolVLA or π0.5, inspect its compatibility requirements and run the published checkpoint in its native environment.",
    action: "Browse policy models",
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
  return (
    <main className={styles.page}>
      <section className={styles.intro}>
        <span className={styles.eyebrow}>WORKFLOW EXAMPLES</span>
        <h1>Choose a starting point.</h1>
        <p>
          Try a live policy, inspect a recorded episode or collect data. The
          matching robot and environment open in Simulate; the advanced editor
          is available for custom workflows.
        </p>
      </section>
      <section aria-label="Workbench examples">
        <div className={`${styles.grid} ${styles.twoColumns}`}>
          {examples.map((example) => (
            <article className={styles.card} key={example.id}>
              <img
                src={`/examples/${example.image}.jpg`}
                alt={
                  example.image.startsWith("panda-")
                    ? example.title
                    : `${example.image === "toolhang" ? "Panda in the trained ToolHang environment" : example.image === "openvla" ? "Panda in LIBERO Spatial" : example.image === "dual-arm" ? "Two arms in a native lifting scene" : "xArm6 in a native cube scene"}`
                }
              />
              <div className={styles.cardContent}>
                <SourceBadge
                  origin={example.id === "vla-demo" ? "example" : "published"}
                >
                  {example.id === "vla-demo"
                    ? "Bundled example"
                    : "Starter setup · no run yet"}
                </SourceBadge>
                <span className={styles.tag}>{example.tag}</span>
                <h2>{example.title}</h2>
                <p>{example.description}</p>
                <a
                  className={styles.primary}
                  href={
                    example.id === "vla"
                      ? "/models/"
                      : `/simulate/?template=${example.id}`
                  }
                >
                  {example.action}
                </a>
              </div>
            </article>
          ))}
        </div>
      </section>
    </main>
  );
}
