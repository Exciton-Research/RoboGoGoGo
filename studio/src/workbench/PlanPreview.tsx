"use client";
import { useEffect, useState } from "react";
import styles from "./workbench.module.css";
type Plan = {
  provider: string;
  model?: string;
  goal: string;
  images_sent: number;
  wall_seconds?: number;
  usage?: Record<string, number>;
  steps: { instruction: string; steps: number }[];
};
export default function PlanPreview({ url }: { url: string }) {
  const [plan, setPlan] = useState<Plan | null>(null),
    [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    void fetch(url, { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) throw Error("Plan could not be loaded");
        return (await response.json()) as Plan;
      })
      .then(setPlan)
      .catch((error) => {
        if (!controller.signal.aborted) setError(error.message);
      });
    return () => controller.abort();
  }, [url]);
  return (
    <section className={styles.result}>
      <h3>Generated instruction plan</h3>
      {error && <p role="alert">{error}</p>}
      {plan && (
        <>
          <p>
            {plan.provider}
            {plan.model ? ` · ${plan.model}` : ""} · {plan.images_sent ?? 0}{" "}
            camera frames sent
            {plan.wall_seconds ? ` · ${plan.wall_seconds.toFixed(1)}s` : ""}
          </p>
          <ol>
            {plan.steps.map((step, index) => (
              <li key={index}>
                {step.instruction}
                <small> · {step.steps} steps</small>
              </li>
            ))}
          </ol>
          {plan.usage && (
            <p>
              Provider usage:{" "}
              {Object.entries(plan.usage)
                .filter(([, value]) => typeof value === "number")
                .map(([key, value]) => `${key}: ${value}`)
                .join(" · ")}
            </p>
          )}
          <p>
            Instruction changes follow budgets. Task success is evaluated
            separately.
          </p>
        </>
      )}
    </section>
  );
}
