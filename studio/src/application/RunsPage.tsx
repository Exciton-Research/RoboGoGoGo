import ActivityList from "./ActivityList";
import ActivityOverview from "./ActivityOverview";
import { SourceLegend } from "./SourceBadge";
import styles from "./application.module.css";

export default function RunsPage() {
  return (
    <main className={styles.page}>
      <section className={styles.intro}>
        <span className={styles.eyebrow}>RUNS</span>
        <h1>Pick up where you left off.</h1>
        <p>
          Open a simulation to watch its recording, or open a training run to
          inspect its checkpoint and resume learning. Active work appears first.
        </p>
        <div className={styles.actions}>
          <a href="/compare/" className={styles.secondaryButton}>
            Compare simulation runs
          </a>
          <a href="/train/" className={styles.secondaryButton}>
            New training run
          </a>
        </div>
      </section>
      <ActivityOverview />
      <SourceLegend />
      <p>
        Finished means the job ended. Open its results to see whether the robot
        achieved the task.
      </p>
      <ActivityList />
    </main>
  );
}
