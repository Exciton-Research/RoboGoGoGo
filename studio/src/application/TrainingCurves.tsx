"use client";
import { useEffect, useState } from "react";
import ResearchChart from "./ResearchChart";
import { useResource } from "./useResource";
import {
  axes,
  defaultMetric,
  metricKeys,
  metricName,
  metricPoints,
  metricCsv,
  numberLabel,
  downloadText,
  type MetricHistory,
} from "./researchMetrics";
import styles from "./application.module.css";
import local from "./research.module.css";
export default function TrainingCurves({
  identity,
  running,
}: {
  identity: string;
  running: boolean;
}) {
  const resource = useResource<MetricHistory>(
    `/online-training/${encodeURIComponent(identity)}/metrics`,
  );
  const [choice, setChoice] = useState("");
  const [axis, setAxis] = useState<keyof typeof axes>("steps");
  const [scale, setScale] = useState<"linear" | "logarithmic">("linear");
  useEffect(() => {
    const sync = () => {
      const query = new URLSearchParams(location.search);
      setChoice(query.get("metric") ?? "");
      const axis = query.get("x") ?? "steps";
      setAxis(
        Object.hasOwn(axes, axis) ? (axis as keyof typeof axes) : "steps",
      );
      setScale(query.get("scale") === "logarithmic" ? "logarithmic" : "linear");
    };
    sync();
    window.addEventListener("popstate", sync);
    return () => window.removeEventListener("popstate", sync);
  }, []);
  const remember = (key: string, value: string) => {
    const url = new URL(location.href);
    url.searchParams.set(key, value);
    window.history.replaceState(null, "", url.pathname + url.search + url.hash);
  };
  useEffect(() => {
    if (!running) return;
    let fetching = false;
    const timer = setInterval(async () => {
      if (fetching) return;
      fetching = true;
      try {
        await resource.refresh();
      } catch {
      } finally {
        fetching = false;
      }
    }, 6000);
    return () => clearInterval(timer);
  }, [running, resource.refresh]);
  // Fetch once more when a live experiment finishes, including its last records.
  useEffect(() => {
    if (!running) void resource.refresh().catch(() => {});
  }, [running, resource.refresh]);
  const rows = resource.data?.records ?? [],
    keys = metricKeys(rows);
  const key = keys.includes(choice) ? choice : defaultMetric(keys);
  const points = metricPoints(rows, key, axis),
    values = points.flatMap((p) => (p.y === null ? [] : [p.y]));
  const positive = values.length > 0 && values.every((v) => v > 0);
  const actualScale =
    scale === "logarithmic" && positive ? "logarithmic" : "linear";
  const hasData = values.length > 0;
  const history = resource.data;
  return (
    <section className={local.section} aria-label="Training curves">
      <h2>Training curves</h2>
      <p>
        Raw recorded measurements. Optimizer loss is separate from native task
        success; no smoothing is applied.
      </p>
      {resource.error && (
        <div role="alert">
          <p>
            {resource.error}{" "}
            {history
              ? "Showing the last loaded snapshot."
              : "Curves are unavailable; the experiment may still be running."}
          </p>
          <button
            className={styles.secondaryButton}
            onClick={() => void resource.refresh().catch(() => {})}
          >
            Retry loading curves
          </button>
        </div>
      )}
      {!history && resource.loading && (
        <p role="status">Loading recorded learning history…</p>
      )}
      {history && !keys.length && (
        <p className={local.empty}>
          No recorded measurements yet. Loss appears after optimizer updates
          begin; setup and initial collection may take time.
        </p>
      )}
      {!!keys.length && (
        <>
          <div className={local.controls}>
            <label>
              Measurement
              <select
                aria-label="Chart measurement"
                value={key}
                onChange={(e) => {
                  setChoice(e.target.value);
                  remember("metric", e.target.value);
                }}
              >
                {keys.map((k) => (
                  <option key={k} value={k}>
                    {metricName(k)}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Horizontal axis
              <select
                aria-label="Chart horizontal axis"
                value={axis}
                onChange={(e) => {
                  setAxis(e.target.value as keyof typeof axes);
                  remember("x", e.target.value);
                }}
              >
                {Object.entries(axes).map(([value, label]) => (
                  <option
                    key={value}
                    value={value}
                    disabled={!rows.some((r) => Number.isFinite(r[value]))}
                  >
                    {label}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Vertical scale
              <select
                aria-label="Chart vertical scale"
                value={actualScale}
                onChange={(e) => {
                  setScale(e.target.value as typeof scale);
                  remember("scale", e.target.value);
                }}
              >
                <option value="linear">Linear</option>
                <option value="logarithmic" disabled={!positive}>
                  Logarithmic · positive values only
                </option>
              </select>
            </label>
          </div>
          {!positive && hasData && (
            <p className={local.caption}>
              Zero or negative values are present. The linear scale preserves
              them.
            </p>
          )}
          {scale === "logarithmic" && !positive && (
            <p role="status">
              Logarithmic view is unavailable for this measurement; showing the
              linear scale.
            </p>
          )}
          {hasData ? (
            <>
              <div className={local.metricSummary}>
                <span>
                  Latest plotted <strong>{numberLabel(values.at(-1))}</strong>
                </span>
                <span>
                  Plotted min{" "}
                  <strong>{numberLabel(Math.min(...values))}</strong>
                </span>
                <span>
                  Plotted max{" "}
                  <strong>{numberLabel(Math.max(...values))}</strong>
                </span>
              </div>
              <ResearchChart
                title={metricName(key)}
                points={points}
                xTitle={axes[axis]}
                yTitle={
                  key.includes("loss")
                    ? "Loss (reported units)"
                    : key === "transitions_per_second"
                      ? "Interactions / s"
                      : "Reported value"
                }
                scale={actualScale}
                identity={identity}
              />
            </>
          ) : (
            <p>
              No values for this measurement on the selected axis. Missing
              values remain gaps.
            </p>
          )}
          <p className={local.caption}>
            <code>{key}</code> · {history?.returned_records.toLocaleString()} of{" "}
            {history?.available_records.toLocaleString()} available records ·
            interaction range {numberLabel(history?.first_step)}–
            {numberLabel(history?.last_step)}. Missing measurements are gaps,
            not zeros.
          </p>
          {history?.sampled && (
            <p className={local.notice}>
              The chart uses evenly sampled records to stay responsive. Short
              spikes may be omitted; download the raw metrics for full analysis.
            </p>
          )}
          {history?.truncated && (
            <p className={local.notice}>
              This view is limited to the latest 8 MB / 50,000 records. Earlier
              measurements remain in the raw download.
            </p>
          )}
          {!!history?.skipped_records && (
            <p className={local.notice}>
              {history.skipped_records} malformed or incomplete records were
              skipped.
            </p>
          )}
          <div className={local.actions}>
            <button
              className={styles.secondaryButton}
              onClick={() =>
                downloadText(
                  metricCsv(rows, key),
                  `${identity}-${key.replaceAll("/", "-")}-plotted.csv`,
                  "text/csv;charset=utf-8",
                )
              }
            >
              Download plotted CSV
            </button>
            <a
              className={styles.secondaryButton}
              href={`/api/workbench/online-training/${encodeURIComponent(identity)}/metrics/raw`}
            >
              Download raw metrics JSONL
            </a>
          </div>
          <details className={local.table}>
            <summary>Recorded values · latest 100 displayed records</summary>
            <div className={local.tableWrap}>
              <table>
                <caption>
                  {metricName(key)} · {identity}
                </caption>
                <thead>
                  <tr>
                    <th>Interactions</th>
                    <th>Optimizer updates</th>
                    <th>Elapsed (s)</th>
                    <th>{metricName(key)}</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.slice(-100).map((row) => (
                    <tr key={row.steps}>
                      <td>{numberLabel(row.steps)}</td>
                      <td>{numberLabel(row.updates)}</td>
                      <td>{numberLabel(row.elapsed_seconds)}</td>
                      <td>{numberLabel(row[key])}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </>
      )}
    </section>
  );
}
