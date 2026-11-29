import type { Catalog, Graph, GraphNode } from "./types";

export function withDefaultGoal(graph: Graph, catalog: Catalog): Graph {
  if (graph.nodes.some((node) => node.type === "goal")) return graph;
  const task = graph.nodes.find((node) => node.type === "task");
  const policy = taskGoal(graph, task?.id).policy;
  const sample = graph.nodes.find((node) => node.type === "sample");
  const preset =
    task?.parameters.preset ??
    (sample?.parameters.sample === "openvla" ? "openvla-libero" : "ur5e-lift");
  const config =
    task?.parameters.config ??
    catalog.presets.find((value) => value.id === preset)?.config;
  const instruction =
    policy?.parameters.instruction ||
    (config as Record<string, unknown> | undefined)?.instruction ||
    "Describe what you want the robot to do.";
  let id = "goal";
  for (let i = 1; graph.nodes.some((node) => node.id === id); i++)
    id = `goal-${i}`;
  return {
    ...graph,
    nodes: [
      ...graph.nodes,
      {
        id,
        type: "goal",
        position: {
          x: 20,
          y: Math.max(0, ...graph.nodes.map((node) => node.position.y)) + 240,
        },
        parameters: { text: String(instruction) },
      },
    ],
    edges: policy
      ? [
          ...graph.edges,
          {
            id: `${id}-goal-${policy.id}`,
            source: id,
            source_port: "goal",
            target: policy.id,
            target_port: "goal",
          },
        ]
      : graph.edges,
  };
}

export function taskGoal(
  graph: Graph,
  taskId?: string,
): { policy?: GraphNode; goal?: GraphNode; text: string } {
  const rollout = graph.nodes.find(
    (node) =>
      node.type === "rollout" &&
      graph.edges.some(
        (edge) =>
          edge.target === node.id &&
          edge.target_port === "task" &&
          edge.source === taskId,
      ),
  );
  const policyId = graph.edges.find(
    (edge) => edge.target === rollout?.id && edge.target_port === "policy",
  )?.source;
  const policy = graph.nodes.find((node) => node.id === policyId);
  const goalId = graph.edges.find(
    (edge) => edge.target === policyId && edge.target_port === "goal",
  )?.source;
  const goal = graph.nodes.find((node) => node.id === goalId);
  return {
    policy,
    goal,
    text: String(
      goal?.parameters.text ?? policy?.parameters.instruction ?? "",
    ).trim(),
  };
}
