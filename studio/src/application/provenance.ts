import type { Graph } from "../workbench/types";

export type Origin =
  "workspace" | "example" | "published" | "imported" | "mixed" | "unknown";
export const originLabels: Record<Origin, string> = {
  workspace: "Your workspace",
  example: "Bundled example",
  published: "Published resource",
  imported: "Imported resource",
  mixed: "Mixed sources",
  unknown: "Source unverified",
};
export const originDescriptions: Record<Origin, string> = {
  workspace:
    "Created or trained on this server; this is not an account ownership claim.",
  example:
    "A supplied recording. Its outcomes are from the original recording, not a new simulation.",
  published:
    "Supplied by a publisher. Reported results are not your own evaluation.",
  imported:
    "Added to this workspace. Importing a model does not mean it was trained here.",
  mixed:
    "Includes both supplied examples and other sources. Check individual source runs.",
  unknown: "The source cannot be established from the saved metadata.",
};
export function graphOrigin(graph?: Pick<Graph, "nodes"> | null): Origin {
  if (!graph) return "unknown";
  const sample = graph.nodes.some((n) => n.type === "sample");
  const live = graph.nodes.some((n) => n.type === "rollout");
  const selection = graph.nodes.some((n) => n.type === "selection");
  if (sample) return live || selection ? "mixed" : "example";
  if (selection) return "unknown";
  return live ? "workspace" : "unknown";
}
export function selectionOrigin(origins: Origin[]): Origin {
  if (!origins.length || origins.includes("unknown")) return "unknown";
  return origins.every((o) => o === origins[0]) ? origins[0] : "mixed";
}
export const activeStatuses = new Set([
  "queued",
  "setting_up",
  "running",
  "cancelling",
  "exporting",
]);
export function statusLabel(status: string): string {
  return (
    (
      {
        queued: "Queued",
        setting_up: "Setting up",
        running: "Running",
        cancelling: "Stopping",
        exporting: "Saving policy",
        succeeded: "Finished",
        completed: "Finished",
        failed: "Failed",
        interrupted: "Interrupted",
        cancelled: "Stopped",
      } as Record<string, string>
    )[status] ?? status.replaceAll("_", " ")
  );
}
