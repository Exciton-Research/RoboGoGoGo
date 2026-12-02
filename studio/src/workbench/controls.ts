import type { Catalog, Graph, Parameters } from "./types";

export function workflowRunMode(graph: Graph) {
  const controls = graph.nodes
    .filter((node) => node.type === "rollout")
    .map((rollout) => {
      const source = graph.edges.find(
        (edge) => edge.target === rollout.id && edge.target_port === "policy",
      )?.source;
      return graph.nodes.find((node) => node.id === source);
    });
  const baselines = controls.filter(
    (node) =>
      node?.type === "policy" &&
      ["motion", "zero", "random"].includes(
        String(node.parameters.kind ?? "zero"),
      ),
  );
  const baselineOnly =
    controls.length > 0 && baselines.length === controls.length;
  return {
    baselineOnly,
    hasBaseline: baselines.length > 0,
    runLabel: baselineOnly
      ? graph.nodes.some((node) => node.type === "dataset")
        ? "Collect baseline data"
        : baselines.every((node) => node?.parameters.kind === "motion")
          ? "Run motion check"
          : "Run baseline check"
      : "Run workflow",
  };
}

export function modelBudgetAdvice(graph: Graph, catalog: Catalog) {
  return graph.nodes
    .filter((node) => node.type === "rollout")
    .flatMap((rollout) => {
      const policyId = graph.edges.find(
        (edge) => edge.target === rollout.id && edge.target_port === "policy",
      )?.source;
      const modelId = graph.edges.find(
        (edge) => edge.target === policyId && edge.target_port === "model",
      )?.source;
      const modelNode = graph.nodes.find(
        (node) => node.id === modelId && node.type === "model",
      );
      const model = catalog.models.find(
        (item) => item.id === modelNode?.parameters.recipe,
      );
      const steps = Number(rollout.parameters.steps ?? 400);
      return model?.published_step_budget && steps < model.published_step_budget
        ? [
            {
              node: rollout.id,
              name: model.name,
              current: steps,
              published: model.published_step_budget,
            },
          ]
        : [];
    });
}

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

export function modelControlKind(runtime?: string) {
  return runtime &&
    ["openvla", "ufactory", "diffusion-toolhang", "sb3-panda"].includes(runtime)
    ? runtime
    : "recipe";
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
    case "sb3-panda":
      return {
        title: "RL Zoo TQC · numeric-goal Panda policy",
        detail:
          "Uses the trained actor with Panda state, object state and a sampled numeric target. RGB is recorded for inspection; goal text does not change the policy. Native episodes end within 50 steps.",
        baseline: false,
      };
    case "diffusion-toolhang":
      return {
        title: "Diffusion Policy · ToolHang task policy",
        detail:
          "Trained to assemble and hang the tool with Panda. Uses full simulator state, including object poses and assembly flags. Does not interpret language.",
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
    case "release":
      return {
        title: "Verified native model release",
        detail:
          "Runs the release with its exact native robot and controller. Language support is declared by the model card.",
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
