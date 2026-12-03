import styles from "./application.module.css";

const sections = [
  {
    name: "Robots & assets",
    description:
      "Robot bodies, objects and scene assets for configuring an experiment.",
    href: "/workbench/#library",
    action: "Browse robots & assets",
  },
  {
    name: "Environments",
    description:
      "Native simulator scenes, task definitions and setup requirements.",
    href: "/simulators/",
    action: "Browse environments",
  },
  {
    name: "Models",
    description:
      "Saved trained policies, published checkpoints and model imports.",
    href: "/models/",
    action: "Browse models",
  },
  {
    name: "Datasets",
    description:
      "Recorded episodes, curated datasets and exports for training.",
    href: "/datasets/",
    action: "Browse datasets",
  },
  {
    name: "Packages",
    description:
      "Install and share reusable environments, policies and complete workflows.",
    href: "/packages/",
    action: "Manage packages",
  },
];
export default function LibraryPage() {
  return (
    <main className={styles.page}>
      <section className={styles.intro}>
        <span className={styles.eyebrow}>LIBRARY</span>
        <h1>The building blocks for your experiments.</h1>
        <p>
          Browse and manage resources here. To run a robot, start in Simulate;
          to learn a policy, start in Train.
        </p>
      </section>
      <div className={`${styles.grid} ${styles.twoColumns}`}>
        {sections.map((s) => (
          <article className={styles.card} key={s.name}>
            <div className={styles.cardContent}>
              <h2>{s.name}</h2>
              <p>{s.description}</p>
              <a className={styles.secondaryButton} href={s.href}>
                {s.action}
              </a>
            </div>
          </article>
        ))}
      </div>
      <section className={styles.section}>
        <h2>Build a custom workflow</h2>
        <p>
          Use the advanced editor to connect custom policies, data and
          evaluation steps.
        </p>
        <a href="/workbench/" className={styles.secondaryButton}>
          Open advanced editor
        </a>
      </section>
    </main>
  );
}
