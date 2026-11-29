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
};
export type NodeDefinition = {
  name: string;
  inputs: string[];
  outputs: string[];
  color: string;
};
export type Preset = {
  id: string;
  name: string;
  description: string;
  config: Parameters;
};
export type Catalog = {
  workspace: string;
  nodes: Record<string, NodeDefinition>;
  presets: Preset[];
  templates: { id: string; description: string; graph: Graph }[];
};
export type Artifact = {
  label: string;
  kind: string;
  path: string;
  url: string;
};
export type NodeRun = {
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
