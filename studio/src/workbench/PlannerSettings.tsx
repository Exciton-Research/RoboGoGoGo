import type { Parameters } from "./types";
import styles from "./workbench.module.css";

export default function PlannerSettings({
  parameters: p,
  update,
}: {
  parameters: Parameters;
  update: (value: Parameters) => void;
}) {
  const provider = String(p.provider ?? "manual");
  return (
    <>
      <label className={styles.field}>
        Planner
        <select
          aria-label="Planner provider"
          value={provider}
          onChange={(e) => update({ provider: e.target.value })}
        >
          <option value="manual">Manual instruction sequence</option>
          <option value="openai">OpenAI</option>
          <option value="anthropic">Anthropic / Claude</option>
        </select>
      </label>
      {provider === "manual" ? (
        <label className={styles.field}>
          Instruction sequence
          <textarea
            aria-label="Instruction sequence"
            rows={6}
            value={String(p.sequence ?? "")}
            onChange={(e) => update({ sequence: e.target.value })}
            placeholder="One instruction per line. Leave blank to use the connected goal."
          />
          <small>
            Up to eight instructions. The total budget is divided evenly between
            them.
          </small>
        </label>
      ) : (
        <>
          <label className={styles.field}>
            Provider model ID
            <input
              value={String(p.model ?? "")}
              onChange={(e) => update({ model: e.target.value })}
              placeholder="Use the default from Settings, or specify a model"
            />
          </label>
          <a href="/settings/">Configure provider connection</a>
        </>
      )}
      <label className={styles.field}>
        Total planning step budget
        <input
          type="number"
          min={1}
          max={10000}
          value={Number(p.budget ?? 400)}
          onChange={(e) => update({ budget: Number(e.target.value) })}
        />
      </label>
      {provider !== "manual" && (
        <label className={styles.checkbox}>
          <input
            type="checkbox"
            checked={Boolean(p.images)}
            onChange={(e) => update({ images: e.target.checked })}
          />
          Send up to two connected simulator camera frames
        </label>
      )}
      <p className={styles.help}>
        {provider === "manual"
          ? "The manual planner runs locally."
          : p.images
            ? "This provider receives the goal, task configuration and up to two simulator frames when you run."
            : "This provider receives the goal and task configuration when you run. Camera frames are not sent."}
      </p>
      <p className={styles.help}>
        Transitions follow declared step budgets; they do not assert subtask
        success. The connected low-level policy must understand the
        instructions. Review the saved plan in the run outputs.
      </p>
    </>
  );
}
