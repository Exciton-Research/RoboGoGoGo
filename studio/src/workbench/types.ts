export type Parameters = Record<string, unknown>;
export type GraphNode = {
  id: string;
  type: string;
  position: { x: number; y: number };
  parameters: Parameters;
};
export type GraphEdge = {
  id: string;
  source: string;
  target: string;
  source_port: string;
  target_port: string;
};
export type Graph = {
  schema: string;
  name: string;
  nodes: GraphNode[];
  edges: GraphEdge[];
  package_lock?: Parameters;
  settings_lock?: Parameters;
};
export type NodeDefinition = {
  name: string;
  inputs: string[];
  optional_inputs?: string[];
  outputs: string[];
  color: string;
};
export type Preset = {
  id: string;
  name: string;
  description: string;
  category: string;
  assets: string[];
  requirements: string;
  compatible_policy_recipes?: string[];
  config: Parameters;
  package?: { id: string; version: string; sha256: string };
};
export type Catalog = {
  workspace: string;
  ycb_objects: { id: string; name: string }[];
  assets: {
    id: string;
    name: string;
    kind: string;
    backends: string[];
    source: string;
    download: string;
    url: string;
    note: string;
  }[];
  models: {
    id: string;
    name: string;
    repository: string;
    approximate_download_gb: number;
    recommended_vram_gb: number;
    license: string | null;
    url: string;
    family: string;
    architecture: string;
    runtime: string;
    adapter: string;
    suite: string;
    environment_label?: string;
    default_device?: string;
    language_conditioned?: boolean;
    published_step_budget?: number;
    status: string;
    validation: string;
    description: string;
  }[];
  nodes: Record<string, NodeDefinition>;
  presets: Preset[];
  templates: {
    id: string;
    description: string;
    graph: Graph;
    category: string;
    requirements: string;
    behavior: string;
  }[];
};
export type Artifact = {
  label: string;
  kind: string;
  path: string;
  url: string;
};
export type NodeRun = {
  started_at?: number;
  phase_started_at?: number;
  heartbeat_at?: number;
  progress?: {
    phase?: string;
    bytes_on_disk?: number;
    approximate_bytes?: number | null;
    step?: number;
    max_steps?: number;
    seed?: number;
    simulation_time?: number;
    instruction?: string;
  } | null;
  status: string;
  message: string;
  artifacts: Artifact[];
};
export type Job = {
  id: string;
  name: string;
  status: string;
  error: string | null;
  graph: Graph;
  created_at: number;
  nodes: Record<string, NodeRun>;
};

export type SceneObservation = {
  diagnostics?: {
    physics?: {
      active_grasps: number;
      stable_grasps: number;
      objects_placed: number;
      max_gripper_force_N: number;
      events: { grasp_losses: number };
    };
  };
  environment_config?: Parameters;
  task_metadata?: Parameters;
  evaluation_scope?: {
    purpose: "baseline" | "policy" | "numeric_goal" | "state_policy";
    instruction_matches_native_task: boolean;
    label: string;
  };
  control_contract?: {
    action_names: string[];
    action_low: number[];
    action_high: number[];
    action_semantics: Parameters;
    state_names: string[];
    camera_shapes: Record<string, number[]>;
    control_hz: number;
  };
  phase: string;
  backend: string;
  task: string;
  robots: string[];
  instruction: string;
  seed: number;
  step: number;
  max_steps: number;
  simulation_time: number;
  updated_at: number;
  images: Record<string, string>;
  state: number[];
  state_names: string[];
  action: number[] | null;
  small_motion_steps?: number;
  reward: number | null;
  success: boolean | null;
  policy: Record<string, unknown> | null;
};
export type SceneUpdate = {
  available: boolean;
  job_status: string;
  node?: string;
  observation?: SceneObservation;
};

export type Recording = {
  instruction?: string;
  path: string;
  label: string;
  steps: number;
  hz: number;
  seed: number;
  task: string;
  success: boolean | null;
};
