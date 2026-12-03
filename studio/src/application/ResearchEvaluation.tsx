"use client";
import ResearchChart from "./ResearchChart";
import local from "./research.module.css";
type Evaluation = {
  successes: number;
  trials: number;
  mean_return: number;
  seeds: number[];
};
export default function ResearchEvaluation({
  before,
  after,
  identity,
  pending,
}: {
  before: Evaluation | null;
  after: Evaluation | null;
  identity: string;
  pending: boolean;
}) {
  if (!before && !after) return null;
  return (
    <div className={local.evaluation}>
      <ResearchChart
        title="Native task success"
        kind="bar"
        identity={identity}
        points={[before, after].map((v, x) => ({
          x,
          y: v && v.trials > 0 ? (100 * v.successes) / v.trials : null,
        }))}
        labels={["Before practice", "After practice"]}
        xTitle="Saved evaluation"
        yTitle="Successful attempts (%)"
        percent
        missingLabel={pending ? "Pending" : "Not recorded"}
      />
      <p className={local.caption}>
        {before
          ? `Before: ${before.successes}/${before.trials} trials.`
          : "Before: not available."}{" "}
        {after
          ? `After: ${after.successes}/${after.trials} trials.`
          : pending
            ? "After: pending; no bar is drawn."
            : "After: not recorded; no bar is drawn."}{" "}
        These are saved trial outcomes from this experiment. Trial counts and
        seeds are listed below; no uncertainty estimate is inferred from a
        single run.
      </p>
    </div>
  );
}
