"use client";

import { CopyCommands } from "./RuntimeGate";
import styles from "./application.module.css";

export default function HelpPage() {
  return (
    <main className={styles.page}>
      <section className={styles.intro}>
        <span className={styles.eyebrow}>GET STARTED</span>
        <h1>One place for robot workflows.</h1>
        <p>
          Settings stay on the left, the workflow graph in the center and the
          robot scene on the right. The selected controller determines what the
          robot does.
        </p>
        <div className={styles.actions}>
          <a className={styles.primary} href="/workbench/">
            Open workbench
          </a>
          <a className={styles.secondaryButton} href="/examples/">
            Browse examples
          </a>
        </div>
      </section>
      <div className={styles.helpGrid}>
        <section>
          <h2>Your first workflow</h2>
          <ol className={styles.steps}>
            <li>
              <strong>Choose a starting workflow.</strong>
              <p>
                Use Examples or the Workflows tab. Recorded examples play
                existing data; live workflows create new simulator runs.
              </p>
            </li>
            <li>
              <strong>Select a robot and scene.</strong>
              <p>
                Robots & assets opens the native scene library. Choose objects
                and settings in the left panel.
              </p>
            </li>
            <li>
              <strong>Check the selected control.</strong>
              <p>
                Motion check sends scripted movements. Zero actions sends zero
                commands. A compatible VLA, Python or LeRobot policy is needed
                to follow language instructions.
              </p>
            </li>
            <li>
              <strong>Edit your goal.</strong>
              <p>
                Type directly in the Goal card or its left settings. Free-form
                goals are allowed. The goal does not create missing objects or
                load a trained model.
              </p>
            </li>
            <li>
              <strong>Run and watch.</strong>
              <p>
                Run workflow opens logs and highlights the active node. The
                camera updates during stepping. Initial simulator setup and
                model loading can take time.
              </p>
            </li>
            <li>
              <strong>Inspect or export.</strong>
              <p>
                Use Runs to reopen an episode, replay cameras, inspect actions
                or download its outputs. Add the dataset node for LeRobot
                export.
              </p>
            </li>
          </ol>
        </section>
        <section>
          <h2>Common questions</h2>
          <article className={styles.answer}>
            <h3>Why is the robot still?</h3>
            <p>
              Check Selected control. Zero actions deliberately sends zero
              commands. Choose Try motion check and run again to test movement,
              or select your compatible learned policy.
            </p>
          </article>
          <article className={styles.answer}>
            <h3>Does every robot come with a VLA?</h3>
            <p>
              Each scene supplies a robot and its native controls. The supplied
              OpenVLA recipe is trained for LIBERO Spatial. Other robots need a
              compatible Python or LeRobot checkpoint.
            </p>
          </article>
          <article className={styles.answer}>
            <h3>What is the Panda example?</h3>
            <p>
              The standalone Panda demo is an optional scripted grasp-and-place
              tool. It has its own object editor and recordings. It is one
              example within the broader project.
            </p>
          </article>
          <article className={styles.answer}>
            <h3>Can I leave the workbench during a run?</h3>
            <p>
              Yes. Jobs continue in the local server. Returning restores the
              selected run, logs and cancel control. Runs lists the other saved
              jobs.
            </p>
          </article>
        </section>
      </div>
      <section className={styles.section}>
        <h2>Start the main app</h2>
        <p>
          From a checkout, use the local launcher. It creates its own Python
          environment and serves the bundled frontend.
        </p>
        <CopyCommands commands={["./robogo"]} />
        <p className={styles.secondary}>
          The main workbench uses port 8765. The optional Panda demo uses 8766,
          and the prototype Studio uses 8767. Each launcher also accepts{" "}
          <code>--port</code>.
        </p>
      </section>
      <section className={styles.section}>
        <h2>Detailed guides</h2>
        <div className={styles.prototypeLinks}>
          <a
            href="https://github.com/Exciton-Research/RoboGoGoGo/blob/main/docs/visual-workflows.md"
            target="_blank"
            rel="noreferrer"
          >
            Workflow guide
          </a>
          <a
            href="https://github.com/Exciton-Research/RoboGoGoGo/blob/main/docs/simulation-library.md"
            target="_blank"
            rel="noreferrer"
          >
            Robot & asset library
          </a>
          <a
            href="https://github.com/Exciton-Research/RoboGoGoGo/blob/main/docs/platform.md"
            target="_blank"
            rel="noreferrer"
          >
            Policy integration
          </a>
        </div>
      </section>
    </main>
  );
}
