import type { Catalog, Graph, Parameters } from "./types.ts";

export function workbenchUrl(
  current: string,
  graph: Graph,
  catalog: Catalog,
  draft: string,
  selected: string | null,
  job: string | null,
): URL {
  const url = new URL(current);
  for (const key of [
    "draft",
    "job",
    "node",
    "backend",
    "task",
    "robot",
    "model",
    "dataset",
    "template",
    "preset",
    "policy",
    "package",
    "packageSettings",
    "planner",
  ])
    url.searchParams.delete(key);
  url.searchParams.set("draft", draft);
  if (job) url.searchParams.set("job", job);
  const focus = graph.nodes.find((node) => node.id === selected);
  if (focus) url.searchParams.set("node", focus.id);
  const task =
    (focus?.type === "task" ? focus : null) ??
    graph.nodes.find((node) => node.type === "task");
  const config = (task?.parameters.config ??
    catalog.presets.find((preset) => preset.id === task?.parameters.preset)
      ?.config ??
    {}) as Parameters;
  for (const key of ["backend", "task"])
    if (typeof config[key] === "string")
      url.searchParams.set(key, String(config[key]));
  if (Array.isArray(config.robots))
    url.searchParams.set("robot", config.robots.join(","));
  const model =
    (focus?.type === "model" ? focus : null) ??
    graph.nodes.find((node) => node.type === "model");
  if (typeof model?.parameters.recipe === "string")
    url.searchParams.set("model", model.parameters.recipe);
  else {
    const policy =
      (focus?.type === "policy" ? focus : null) ??
      graph.nodes.find((node) => node.type === "policy");
    if (typeof policy?.parameters.kind === "string")
      url.searchParams.set("model", policy.parameters.kind);
  }
  const selection =
    (focus?.type === "selection" ? focus : null) ??
    graph.nodes.find((node) => node.type === "selection");
  if (typeof selection?.parameters.selection === "string")
    url.searchParams.set("dataset", selection.parameters.selection);
  return url;
}

// Moving nodes and renaming a workflow do not detach its recorded run.
export function workflowContent(graph: Graph): string {
  return JSON.stringify(
    {
      nodes: graph.nodes.map(({ id, type, parameters }) => ({
        id,
        type,
        parameters,
      })),
      edges: graph.edges,
      package_lock: graph.package_lock,
      settings_lock: graph.settings_lock,
    },
    (_key, value: unknown) =>
      value && typeof value === "object" && !Array.isArray(value)
        ? Object.fromEntries(
            Object.entries(value).sort(([a], [b]) => a.localeCompare(b)),
          )
        : value,
  );
}

export function selectionChanged(previous: URL, next: URL): boolean {
  return ["job", "node", "backend", "task", "robot", "model", "dataset"].some(
    (key) => previous.searchParams.get(key) !== next.searchParams.get(key),
  );
}
