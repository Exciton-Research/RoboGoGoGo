import type { Catalog, Graph, Parameters } from "./types";

export function openVlaWorkflow(
  catalog: Catalog,
  config: Parameters,
  goal: string,
): Graph {
  if (
    config.backend !== "libero" ||
    !String(config.task).startsWith("libero_spatial/")
  )
    throw new Error(
      "The supplied OpenVLA checkpoint requires a LIBERO Spatial scene.",
    );
  const graph = structuredClone(
    catalog.templates.find((value) => value.id === "vla")!.graph,
  );
  graph.nodes.find((node) => node.type === "task")!.parameters = {
    config: {
      ...config,
      camera_size: [256, 256],
      control_hz: 20,
      kwargs: {
        settle_steps: 10,
        settle_action: [0, 0, 0, 0, 0, 0, -1],
        ...((config.kwargs as Parameters) ?? {}),
      },
    },
  };
  graph.nodes.find((node) => node.type === "goal")!.parameters.text =
    goal || String(config.instruction ?? "");
  return graph;
}

export function controlSummary(kind?: string) {
  switch (kind) {
    case "motion":
      return {
        title: "Motion check · scripted movement",
        detail:
          "Moves the native controls with a smooth test signal. Ignores the goal.",
        baseline: true,
      };
    case "zero":
    case undefined:
      return {
        title: "Zero actions · native baseline",
        detail:
          "Sends native zero commands clipped to the controller bounds. Position-target controllers can move toward zero. Ignores the goal.",
        baseline: true,
      };
    case "random":
      return {
        title: "Random actions · simulation baseline",
        detail: "Samples native controls at random. Ignores the goal.",
        baseline: true,
      };
    case "openvla":
      return {
        title: "OpenVLA · language-conditioned policy",
        detail:
          "Runs the selected checkpoint locally with your goal and camera observations.",
        baseline: false,
      };
    case "ufactory":
      return {
        title: "DDPG · numeric-goal state policy",
        detail:
          "Controls xArm6 from EEF state and the sampled numeric target. Does not interpret language or images.",
        baseline: false,
      };
    case "recipe":
      return {
        title: "Learned model · language-conditioned policy",
        detail:
          "Runs the selected recipe with its saved preprocessing and your instruction.",
        baseline: false,
      };
    case "process":
      return {
        title: "Local model process",
        detail:
          "Uses the declared model process and native observation/action contract.",
        baseline: false,
      };
    case "lerobot":
      return {
        title: "LeRobot checkpoint",
        detail:
          "Runs your checkpoint with its saved robot and control contract.",
        baseline: false,
      };
    default:
      return {
        title: "Your Python policy",
        detail:
          "Runs your policy factory with the native observations and instruction.",
        baseline: false,
      };
  }
}
