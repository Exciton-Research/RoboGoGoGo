"use client";
import { useEffect, useRef } from "react";
import {
  Chart,
  LineController,
  BarController,
  LineElement,
  BarElement,
  PointElement,
  LinearScale,
  LogarithmicScale,
  Legend,
  Tooltip,
  Title,
} from "chart.js";
import type { Point } from "./researchMetrics";
import { numberLabel } from "./researchMetrics";
import styles from "./application.module.css";
import local from "./research.module.css";
Chart.register(
  LineController,
  BarController,
  LineElement,
  BarElement,
  PointElement,
  LinearScale,
  LogarithmicScale,
  Legend,
  Tooltip,
  Title,
);
export default function ResearchChart({
  title,
  points,
  xTitle,
  yTitle,
  scale = "linear",
  kind = "line",
  labels,
  percent = false,
  identity,
  missingLabel = "Unknown",
}: {
  title: string;
  points: Point[];
  xTitle: string;
  yTitle: string;
  scale?: "linear" | "logarithmic";
  kind?: "line" | "bar";
  labels?: string[];
  percent?: boolean;
  identity: string;
  missingLabel?: string;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const instance = useRef<Chart<"line" | "bar", Point[]> | null>(null);
  const text = JSON.stringify(labels);
  useEffect(() => {
    if (!canvas.current) return;
    const categories = text ? (JSON.parse(text) as string[]) : undefined;
    const chart = new Chart<"line" | "bar", Point[]>(canvas.current, {
      type: kind,
      data: {
        datasets: [
          {
            label: title,
            data: [],
            borderColor: "#82bdff",
            backgroundColor:
              kind === "bar" ? ["#8895ae", "#82bdff"] : "#82bdff",
            borderWidth: 2,
            pointRadius: 2,
            pointHoverRadius: 5,
            spanGaps: false,
            tension: 0,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        parsing: false,
        interaction: { mode: "nearest", axis: "x", intersect: false },
        plugins: {
          legend: { labels: { color: "#d0d8e5", boxWidth: 14 } },
          title: {
            display: true,
            text: `Run ${identity}`,
            color: "#a8b4c7",
            font: { size: 11 },
          },
          tooltip: {
            callbacks: {
              title: (items) =>
                items.length
                  ? `${xTitle}: ${categories?.[items[0].parsed.x ?? -1] ?? numberLabel(items[0].parsed.x)}`
                  : "",
              label: (item) =>
                `${title}: ${numberLabel(item.parsed.y)}${percent ? "%" : ""}`,
            },
          },
        },
        scales: {
          x: {
            type: "linear",
            min: categories ? -0.5 : undefined,
            max: categories ? categories.length - 0.5 : undefined,
            title: { display: true, text: xTitle, color: "#c0cadd" },
            grid: { color: "#2c3543" },
            afterBuildTicks: categories
              ? (axis) => {
                  axis.ticks = categories.map((_, value) => ({ value }));
                }
              : undefined,
            ticks: {
              color: "#a8b4c7",
              maxRotation: 0,
              maxTicksLimit: 6,
              stepSize: categories ? 1 : undefined,
              callback: categories
                ? (value) => categories[Number(value)] ?? ""
                : undefined,
            },
          },
          y: {
            type: scale,
            beginAtZero: percent,
            min: percent ? 0 : undefined,
            max: percent ? 100 : undefined,
            title: { display: true, text: yTitle, color: "#c0cadd" },
            grid: { color: "#2c3543" },
            ticks: { color: "#a8b4c7", maxTicksLimit: 6 },
          },
        },
      },
      plugins: [
        {
          id: "export-background",
          afterDatasetsDraw: (chart) => {
            if (kind !== "bar") return;
            const ctx = chart.ctx;
            ctx.save();
            ctx.fillStyle = "#dfe5ef";
            ctx.font = "12px sans-serif";
            ctx.textAlign = "center";
            for (const point of chart.data.datasets[0].data as Point[]) {
              const x = chart.scales.x.getPixelForValue(point.x);
              const y = Math.max(
                chart.chartArea.top + 14,
                chart.scales.y.getPixelForValue(point.y ?? 0) - 8,
              );
              ctx.fillText(
                point.y === null
                  ? missingLabel
                  : `${numberLabel(point.y)}${percent ? "%" : ""}`,
                x,
                y,
              );
            }
            ctx.restore();
          },
          beforeDraw: (chart) => {
            const ctx = chart.ctx;
            ctx.save();
            ctx.globalCompositeOperation = "destination-over";
            ctx.fillStyle = "#161b22";
            ctx.fillRect(0, 0, chart.width, chart.height);
            ctx.restore();
          },
        },
      ],
    });
    instance.current = chart;
    return () => {
      chart.destroy();
      instance.current = null;
    };
  }, [
    title,
    xTitle,
    yTitle,
    scale,
    kind,
    text,
    percent,
    identity,
    missingLabel,
  ]);
  useEffect(() => {
    if (instance.current) {
      instance.current.data.datasets[0].data = points;
      instance.current.update("none");
    }
  }, [
    points,
    title,
    xTitle,
    yTitle,
    scale,
    kind,
    text,
    percent,
    identity,
    missingLabel,
  ]);
  return (
    <figure className={local.figure}>
      <figcaption>{title}</figcaption>
      <div className={local.canvas}>
        <canvas
          ref={canvas}
          role="img"
          aria-label={`${title} by ${xTitle}`}
          data-points={points.filter((p) => p.y !== null).length}
        >
          Recorded values are also available in the data table.
        </canvas>
      </div>
      <button
        className={styles.secondaryButton}
        onClick={() => {
          if (!canvas.current) return;
          const a = document.createElement("a");
          a.download = `${identity}-${title.replaceAll(/[^a-z0-9]/gi, "-")}.png`;
          a.href = canvas.current.toDataURL("image/png");
          a.click();
        }}
      >
        Download {title} PNG
      </button>
    </figure>
  );
}
