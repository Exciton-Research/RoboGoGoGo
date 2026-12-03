export type MetricRow = Record<string, number>;
export type MetricHistory = {
  records: MetricRow[];
  available_records: number;
  returned_records: number;
  sampled: boolean;
  truncated: boolean;
  skipped_records: number;
  first_step: number | null;
  last_step: number | null;
};
export type Point = { x: number; y: number | null };
const names: Record<string, string> = {
  "train/critic_loss": "Critic loss",
  "train/actor_loss": "Actor loss",
  "train/total_loss": "Total model loss",
  "train/consistency_loss": "Dynamics consistency loss",
  "train/reward_loss": "Reward prediction loss",
  "train/value_loss": "Value loss",
  "train/pi_loss": "Policy loss",
  "train/ent_coef": "Entropy coefficient",
  "train/ent_coef_loss": "Entropy coefficient loss",
  "train/learning_rate": "Learning rate",
  "physics/active_grasps": "Active grasps",
  "physics/objects_placed": "Objects placed",
  transitions_per_second: "Reported interaction throughput",
};
export const axes = {
  steps: "Environment interactions",
  updates: "Optimizer updates",
  elapsed_seconds: "Training elapsed time (s)",
};
export function metricName(key: string) {
  return names[key] ?? key.replaceAll("_", " ");
}
export function metricKeys(rows: MetricRow[]) {
  const keys = [...new Set(rows.flatMap((row) => Object.keys(row)))].filter(
    (key) => !(key in axes) && rows.some((row) => Number.isFinite(row[key])),
  );
  return keys.sort(
    (a, b) =>
      Number(!a.includes("loss")) - Number(!b.includes("loss")) ||
      a.localeCompare(b),
  );
}
export function defaultMetric(keys: string[]) {
  return (
    ["train/total_loss", "train/critic_loss", "train/actor_loss"].find((key) =>
      keys.includes(key),
    ) ??
    keys[0] ??
    ""
  );
}
export function metricPoints(
  rows: MetricRow[],
  key: string,
  axis: keyof typeof axes,
): Point[] {
  return rows
    .filter((row) => Number.isFinite(row[axis]))
    .map((row) => ({
      x: row[axis],
      y: Number.isFinite(row[key]) ? row[key] : null,
    }))
    .sort((a, b) => a.x - b.x);
}
export function numberLabel(value: number | null | undefined) {
  if (value == null || !Number.isFinite(value)) return "Not reported";
  if (value === 0) return "0";
  return Math.abs(value) < 0.001 || Math.abs(value) >= 1e6
    ? value.toExponential(3)
    : value.toLocaleString(undefined, { maximumFractionDigits: 5 });
}
export function durationLabel(seconds?: number) {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0)
    return "Not reported";
  const minutes = Math.floor(seconds / 60),
    hours = Math.floor(minutes / 60);
  return hours
    ? `${hours}h ${minutes % 60}m`
    : minutes
      ? `${minutes}m ${Math.floor(seconds % 60)}s`
      : `${Math.floor(seconds)}s`;
}
function csvCell(value: string | number | null) {
  if (value === null) return "";
  if (typeof value === "number") return String(value);
  const safe = /^[=+@-]/.test(value) ? "'" + value : value;
  return '"' + safe.replaceAll('"', '""') + '"';
}
export function metricCsv(rows: MetricRow[], key: string) {
  return (
    [
      [
        "environment_interactions",
        "optimizer_updates",
        "elapsed_seconds",
        "metric",
        "value",
      ],
      ...rows.map((row) => [
        row.steps ?? null,
        row.updates ?? null,
        row.elapsed_seconds ?? null,
        key,
        Number.isFinite(row[key]) ? row[key] : null,
      ]),
    ]
      .map((row) => row.map(csvCell).join(","))
      .join("\r\n") + "\r\n"
  );
}
export function downloadText(
  value: string,
  filename: string,
  type = "application/json",
) {
  const url = URL.createObjectURL(new Blob([value], { type }));
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
