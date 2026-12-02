"use client";

import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type RefObject,
} from "react";
import {
  ReactFlow,
  ReactFlowProvider,
  Background,
  Controls,
  MiniMap,
  Handle,
  Position,
  addEdge,
  useNodesState,
  useEdgesState,
  type Node,
  type NodeProps,
  type Connection,
  type Edge,
} from "@xyflow/react";
import {
  Box,
  Cpu,
  Camera,
  Bot,
  Play,
  Film,
  Database,
  FileVideo,
  Plus,
  Download,
  Upload,
  Square,
  X,
  Check,
  RotateCcw,
  Trash2,
  ExternalLink,
  ChevronDown,
  Settings2,
  Target,
  LoaderCircle,
} from "lucide-react";
import "@xyflow/react/dist/style.css";
import styles from "./workbench.module.css";
import RobotScene from "./RobotScene";
import ModelSettings from "./ModelSettings";
import PlannerSettings from "./PlannerSettings";
import PlanPreview from "./PlanPreview";
import SceneLibrary from "./SceneLibrary";
import EnvironmentTemplates from "./EnvironmentTemplates";
import { api } from "./client";
import { templateSections } from "./templates";
import { selectionChanged, workbenchUrl, workflowContent } from "./location";
import { taskGoal, withDefaultGoal } from "./goals";
import {
  controlSummary,
  modelControlKind,
  openVlaWorkflow,
  workflowRunMode,
  modelBudgetAdvice,
} from "./controls";
import type {
  Artifact,
  Catalog,
  Graph,
  GraphNode,
  Job,
  NodeDefinition,
  Parameters,
} from "./types";

const ICONS: Record<string, typeof Box> = {
  goal: Target,
  task: Box,
  model: Cpu,
  adapter: Settings2,
  viewer: Camera,
  policy: Bot,
  rollout: Play,
  sample: FileVideo,
  report: Film,
  dataset: Database,
  selection: Database,
};
const ACTIVE = ["queued", "running"];
const STORAGE = "robogogogo.visual-workflow.v1";
const RUN_STORAGE = "robogogogo.selected-run.";
type NodeData = Record<string, unknown> & {
  kind: string;
  parameters: Parameters;
  definition: NodeDefinition;
  subtitle: string;
  status?: string;
  onGoalChange?: (text: string) => void;
  onUseTaskGoal?: () => void;
  executionLabel?: string;
  executionDetail?: string;
};
type FlowNode = Node<NodeData>;

function WorkflowNode({ id, data, selected }: NodeProps<FlowNode>) {
  const Icon = ICONS[data.kind] ?? Box;
  return (
    <div
      className={`${styles.node} ${selected ? styles.selected : ""} ${styles[data.status ?? "idle"] ?? ""}`}
      data-run-status={data.status ?? "idle"}
      style={{ borderTopColor: data.definition.color }}
    >
      {data.status === "running" && (
        <div className={styles.nodeRunBadge}>
          <LoaderCircle size={11} className={styles.spin} /> RUNNING
        </div>
      )}
      <div className={styles.nodeHeading}>
        <span style={{ color: data.definition.color }}>
          <Icon size={19} />
        </span>
        <strong>{data.definition.name}</strong>
        <span
          className={`${styles.nodeStatus} ${styles[data.status ?? "idle"] ?? ""}`}
          title={data.status ?? "Not run"}
        />
      </div>
      {data.kind === "goal" ? (
        <textarea
          className={`${styles.goalInput} nodrag nopan nowheel`}
          aria-label={`Goal text for ${id}`}
          maxLength={1000}
          value={String(data.parameters.text ?? "")}
          onChange={(event) => data.onGoalChange?.(event.target.value)}
          onKeyDown={(event) => event.stopPropagation()}
          placeholder="Enter your goal"
        />
      ) : (
        <p>{data.subtitle}</p>
      )}
      {data.kind === "goal" && data.onUseTaskGoal && (
        <button
          className={`${styles.useTaskGoal} nodrag nopan`}
          onClick={(event) => {
            event.stopPropagation();
            data.onUseTaskGoal?.();
          }}
        >
          Use example goal
        </button>
      )}
      <div className={styles.ports}>
        <div>
          {data.definition.inputs.map((port) => (
            <div
              key={port}
              title={
                data.definition.optional_inputs?.includes(port)
                  ? "Optional: uses the simulator task instruction when disconnected"
                  : undefined
              }
            >
              <Handle
                type="target"
                position={Position.Left}
                id={port}
                style={{
                  top: "50%",
                  left: -16,
                  background: data.definition.color,
                }}
              />
              <span>{port}</span>
            </div>
          ))}
        </div>
        <div>
          {data.definition.outputs.map((port) => (
            <div key={port}>
              <span>{port}</span>
              <Handle
                type="source"
                position={Position.Right}
                id={port}
                style={{
                  top: "50%",
                  right: -16,
                  background: data.definition.color,
                }}
              />
            </div>
          ))}
        </div>
      </div>
      <div className={styles.nodeExecution} title={data.executionDetail}>
        <strong>{data.executionLabel}</strong>
        <span>{data.executionDetail}</span>
      </div>
    </div>
  );
}
const nodeTypes = { workflow: WorkflowNode };

function exportGraph(graph: Graph) {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(graph, null, 2)], { type: "application/json" }),
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = `${graph.name.replace(/[^a-z0-9]+/gi, "-").toLowerCase() || "workflow"}.json`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function Editor() {
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [name, setName] = useState("My robot workflow");
  const [packageMetadata, setPackageMetadata] = useState<{
    package_lock?: Parameters;
    settings_lock?: Parameters;
  }>({});
  const [nodes, setNodes, onNodesChange] = useNodesState<FlowNode>([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const [log, setLog] = useState("");
  const [showLog, setShowLog] = useState(false);
  const [preview, setPreview] = useState<Artifact | null>(null);
  const [runtimes, setRuntimes] = useState<
    { id: string; installed: boolean; python?: string | null }[]
  >([]);
  const [showRuntimes, setShowRuntimes] = useState(false);
  const [showLibrary, setShowLibrary] = useState(false);
  const [templateEnvironment, setTemplateEnvironment] = useState<{
    parameters: Parameters;
    goal?: string;
  } | null>(null);
  const [history, setHistory] = useState<Graph[]>([]);
  const [fitKey, setFitKey] = useState(0);
  const [sidebarTab, setSidebarTab] = useState<
    "settings" | "workflows" | "nodes" | "runs"
  >("settings");
  const inputRef = useRef<HTMLInputElement>(null);
  const goalInputRef = useRef<HTMLTextAreaElement>(null);
  const logRef = useRef<HTMLPreElement>(null);
  const followLog = useRef(true);
  const [now, setNow] = useState(Date.now());
  const loaded = useRef(false);
  const runRestored = useRef(false);
  const [locationRevision, setLocationRevision] = useState(0);
  const [locationReady, setLocationReady] = useState(false);
  const [savedDraft, setSavedDraft] = useState<{
    json: string;
    id: string;
  } | null>(null);
  const replaceNextLocation = useRef(true);
  const route = useRef("");
  const draftCache = useRef(new Map<string, string>());

  const graph = useMemo<Graph>(
    () => ({
      ...packageMetadata,
      schema: "robogogogo-workflow-v1",
      name,
      nodes: nodes.map((n) => ({
        id: n.id,
        type: n.data.kind,
        position: n.position,
        parameters: n.data.parameters,
      })),
      edges: edges.map((e) => ({
        id: e.id,
        source: e.source,
        target: e.target,
        source_port: e.sourceHandle ?? "",
        target_port: e.targetHandle ?? "",
      })),
    }),
    [name, nodes, edges, packageMetadata],
  );

  const loadGraph = useCallback(
    (value: Graph, definitions: Catalog, preferredNode?: string | null) => {
      if (
        !Array.isArray(value.nodes) ||
        !Array.isArray(value.edges) ||
        value.schema !== "robogogogo-workflow-v1"
      )
        throw new Error("This file is not a RoboGoGoGo workflow.");
      if (value.nodes.some((n) => !definitions.nodes[n.type]))
        throw new Error("The workflow contains an unsupported node type.");
      value = withDefaultGoal(value, definitions);
      setName(value.name);
      setPackageMetadata({
        package_lock: value.package_lock,
        settings_lock: value.settings_lock,
      });
      setSelected(
        value.nodes.find((n) => n.id === preferredNode)?.id ??
          value.nodes.find((n) => n.type === "task")?.id ??
          value.nodes[0]?.id ??
          null,
      );
      setSidebarTab("settings");
      setNodes(
        value.nodes.map((n) => ({
          id: n.id,
          type: "workflow",
          position: n.position,
          data: {
            kind: n.type,
            parameters: n.parameters,
            definition: definitions.nodes[n.type],
            subtitle: "",
          },
        })),
      );
      setEdges(
        value.edges.map((e) => ({
          id: e.id,
          source: e.source,
          target: e.target,
          sourceHandle: e.source_port,
          targetHandle: e.target_port,
          type: "smoothstep",
        })),
      );
      setError("");
      setNotice("");
      setFitKey((k) => k + 1);
    },
    [setNodes, setEdges],
  );

  useEffect(() => {
    const restore = () => {
      const next = window.location.pathname + window.location.search;
      if (next === route.current) return; // Hash-only navigation keeps the canvas.
      route.current = next;
      setLocationReady(false);
      replaceNextLocation.current = true;
      setLocationRevision((value) => value + 1);
    };
    window.addEventListener("popstate", restore);
    return () => window.removeEventListener("popstate", restore);
  }, []);

  useEffect(() => {
    let live = true;
    loaded.current = false;
    runRestored.current = false;
    setLocationReady(false);
    const url = new URL(window.location.href);
    route.current = url.pathname + url.search;
    const requestedJob = url.searchParams.get("job");
    const draftId = url.searchParams.get("draft");
    const packageId = url.searchParams.get("package");
    const policyId = url.searchParams.get("policy");
    const templateId = url.searchParams.get("template");
    const presetId = url.searchParams.get("preset");
    void (async () => {
      const value = await api<Catalog>("/catalog");
      let next: Graph | null = null;
      let restoredJob: Job | null = null;
      // Explicit links take precedence over this browser's previous draft/run.
      if (requestedJob) {
        restoredJob = await api<Job>(
          `/jobs/${encodeURIComponent(requestedJob)}`,
        );
        next = restoredJob.graph;
      } else if (draftId) {
        next = (
          await api<{ graph: Graph }>(`/drafts/${encodeURIComponent(draftId)}`)
        ).graph;
      } else if (packageId) {
        const settings = url.searchParams.get("packageSettings");
        next = (
          await api<{ graph: Graph }>(
            `/packages/${encodeURIComponent(packageId)}/workflow${settings ? `?settings=${encodeURIComponent(settings)}` : ""}`,
          )
        ).graph;
      } else if (policyId) {
        next = (
          await api<{ graph: Graph }>(
            `/policies/${encodeURIComponent(policyId)}`,
          )
        ).graph;
      } else if (presetId) {
        const recommendations = await api<{
          options: { recommended: boolean; graph: Graph }[];
        }>("/recommendations", { parameters: { preset: presetId } });
        next =
          recommendations.options.find((option) => option.recommended)?.graph ??
          null;
        if (!next)
          throw new Error(
            "No compatible workflow is available for this simulator scene.",
          );
      } else if (templateId) {
        const template = value.templates.find((item) => item.id === templateId);
        if (!template)
          throw new Error("The requested workflow template does not exist.");
        next = structuredClone(template.graph);
        const planner = url.searchParams.get("planner");
        const node = next.nodes.find((node) => node.type === "planner");
        if (node && (planner === "openai" || planner === "anthropic"))
          node.parameters.provider = planner;
      } else {
        try {
          const saved = localStorage.getItem(STORAGE);
          if (saved) next = JSON.parse(saved) as Graph;
          const identity = localStorage.getItem(RUN_STORAGE + value.workspace);
          if (identity) {
            const previous = await api<Job>(
              `/jobs/${encodeURIComponent(identity)}`,
            );
            if (
              !next ||
              workflowContent(withDefaultGoal(next, value)) ===
                workflowContent(withDefaultGoal(previous.graph, value))
            ) {
              restoredJob = previous;
              next ??= previous.graph;
            }
          }
        } catch {
          /* A damaged local draft or old run cannot block startup. */
        }
      }
      if (!live) return;
      next ??= (
        value.templates.find((t) => t.id === "policy") ?? value.templates[0]
      ).graph;
      setCatalog(value);
      loadGraph(next, value, url.searchParams.get("node"));
      setJob(restoredJob);
      setShowLog(!!restoredJob && ACTIVE.includes(restoredJob.status));
      setHistory([]);
      replaceNextLocation.current = true;
      loaded.current = true;
      runRestored.current = true;
      setLocationReady(true);
    })().catch((error) => {
      if (live) setError(`Could not open workbench link: ${error.message}`);
    });
    api<Job[]>("/jobs")
      .then((value) => {
        if (live) setJobs(value);
      })
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [loadGraph, locationRevision]);

  const graphJson = JSON.stringify(graph);
  useEffect(() => {
    if (!locationReady) return;
    const cached = draftCache.current.get(graphJson);
    if (cached) {
      setSavedDraft({ json: graphJson, id: cached });
      return;
    }
    let live = true;
    const timer = setTimeout(() => {
      void api<{ id: string }>("/drafts", JSON.parse(graphJson))
        .then(({ id }) => {
          draftCache.current.set(graphJson, id);
          if (live) setSavedDraft({ json: graphJson, id });
        })
        .catch((error) => {
          if (live)
            setNotice(
              `The workbench link could not be saved: ${error.message}. Your browser draft is still available.`,
            );
        });
    }, 350);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [graphJson, locationReady]);

  useEffect(() => {
    if (!locationReady || !catalog || savedDraft?.json !== graphJson) return;
    const previous = new URL(window.location.href);
    const matchingJob =
      job &&
      workflowContent(withDefaultGoal(job.graph, catalog)) ===
        workflowContent(graph)
        ? job.id
        : null;
    const next = workbenchUrl(
      previous.href,
      graph,
      catalog,
      savedDraft.id,
      selected,
      matchingJob,
    );
    if (next.href !== previous.href) {
      const push =
        !replaceNextLocation.current && selectionChanged(previous, next);
      window.history[push ? "pushState" : "replaceState"](
        window.history.state,
        "",
        next.pathname + next.search + next.hash,
      );
    }
    route.current = next.pathname + next.search;
    replaceNextLocation.current = false;
  }, [locationReady, catalog, savedDraft, graphJson, graph, selected, job?.id]);

  useEffect(() => {
    if (!catalog || !runRestored.current) return;
    try {
      const key = RUN_STORAGE + catalog.workspace;
      if (job) localStorage.setItem(key, job.id);
      else localStorage.removeItem(key);
    } catch {
      /* Run history remains available from the server. */
    }
  }, [job?.id, catalog]);

  const latestDraft = useRef(graph);
  latestDraft.current = graph;
  useEffect(() => {
    const save = () => {
      if (!loaded.current) return;
      try {
        localStorage.setItem(STORAGE, JSON.stringify(latestDraft.current));
      } catch {
        /* Export remains available. */
      }
    };
    window.addEventListener("pagehide", save);
    return () => {
      save();
      window.removeEventListener("pagehide", save);
    };
  }, []);

  useEffect(() => {
    const change = () => {
      const hash = window.location.hash;
      setShowLibrary(hash === "#library");
      if (hash === "#runs") setSidebarTab("runs");
      if (hash === "#workflows") setSidebarTab("workflows");
    };
    change();
    window.addEventListener("hashchange", change);
    return () => window.removeEventListener("hashchange", change);
  }, []);

  useEffect(() => {
    if (!loaded.current) return;
    const hash = window.location.hash;
    const next =
      sidebarTab === "runs" && hash !== "#library"
        ? "#runs"
        : sidebarTab !== "runs" && hash === "#runs"
          ? ""
          : hash;
    if (next !== hash) {
      window.history.replaceState(
        null,
        "",
        window.location.pathname + window.location.search + next,
      );
      window.dispatchEvent(new HashChangeEvent("hashchange"));
    }
  }, [sidebarTab]);

  useEffect(() => {
    if (!loaded.current) return;
    const timer = setTimeout(() => {
      try {
        localStorage.setItem(STORAGE, JSON.stringify(graph));
      } catch {
        setNotice("Browser storage is full. Export the workflow to save it.");
      }
    }, 350);
    return () => clearTimeout(timer);
  }, [graph]);

  useEffect(() => {
    if (!job || !ACTIVE.includes(job.status)) return;
    let live = true;
    const timer = setInterval(() => {
      api<Job>(`/jobs/${job.id}`)
        .then((value) => {
          if (!live) return;
          setJob(value);
          if (!ACTIVE.includes(value.status)) {
            api<Job[]>("/jobs")
              .then(setJobs)
              .catch(() => {});
            if (value.error) setError(value.error);
          }
        })
        .catch((e) => {
          if (live) setError(e.message);
        });
    }, 1000);
    return () => {
      live = false;
      clearInterval(timer);
    };
  }, [job?.id, job?.status]);

  useEffect(() => {
    if (!showLog || !job) return;
    let live = true;
    const update = () =>
      api<{ text: string }>(`/jobs/${job.id}/log`)
        .then((value) => {
          if (live) setLog(value.text);
        })
        .catch(() => {});
    void update();
    const timer = setInterval(update, 1500);
    return () => {
      live = false;
      clearInterval(timer);
    };
  }, [showLog, job?.id]);

  useEffect(() => {
    if (!job || !ACTIVE.includes(job.status)) return;
    setNow(Date.now());
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [job?.id, job?.status]);
  useEffect(() => {
    if (showLog && followLog.current && logRef.current)
      logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [log, showLog]);
  useEffect(() => {
    if (!showLog) return;
    const timer = setTimeout(() => setFitKey((value) => value + 1), 100);
    return () => clearTimeout(timer);
  }, [showLog]);
  const clearResult = () =>
    setJob((current) =>
      current && ACTIVE.includes(current.status) ? current : null,
    );
  const remember = () => setHistory((values) => [...values.slice(-29), graph]);
  const selectNode = nodes.find((n) => n.id === selected);
  const selectedRun = selected ? job?.nodes[selected] : null;
  const active = busy || !!(job && ACTIVE.includes(job.status));
  const runMode = workflowRunMode(graph);
  const budgetAdvice = catalog ? modelBudgetAdvice(graph, catalog) : [];
  const artifacts = job
    ? Object.values(job.nodes).flatMap((value) => value.artifacts)
    : [];
  const run = async (value = graph) => {
    setError("");
    setNotice("");
    setBusy(true);
    setPreview(null);
    try {
      const result = await api<Job>("/jobs", value);
      setJob(result);
      setLog("");
      setShowLog(true);
      followLog.current = true;
      setJobs((previous) => [result, ...previous]);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  };
  const validate = async () => {
    try {
      await api("/validate", graph);
      setError("");
      setNotice("Connections and settings are valid. Ready to run.");
    } catch (e) {
      setError((e as Error).message);
      setNotice("");
    }
  };
  const updateParams = (changes: Parameters) => {
    remember();
    clearResult();
    if (
      selectNode?.data.kind === "model" &&
      typeof changes.recipe === "string" &&
      catalog
    ) {
      const model = catalog.models.find((item) => item.id === changes.recipe);
      const adapters = new Set(
        graph.edges
          .filter(
            (edge) => edge.source === selected && edge.target_port === "model",
          )
          .map((edge) => edge.target),
      );
      const tasks = new Set(
        graph.edges
          .filter(
            (edge) => adapters.has(edge.target) && edge.target_port === "task",
          )
          .map((edge) => edge.source),
      );
      setNodes((previous) =>
        previous.map((node) => {
          if (node.id === selected)
            return {
              ...node,
              data: {
                ...node.data,
                parameters: { ...node.data.parameters, ...changes },
              },
            };
          if (adapters.has(node.id))
            return {
              ...node,
              data: {
                ...node.data,
                parameters: { ...node.data.parameters, profile: "auto" },
              },
            };
          if (tasks.has(node.id) && model) {
            const original = (node.data.parameters.config ??
              catalog.presets.find(
                (item) => item.id === node.data.parameters.preset,
              )?.config ??
              {}) as Parameters;
            const kwargs = { ...((original.kwargs ?? {}) as Parameters) };
            if (model.adapter === "lerobot-libero") kwargs.state_mode = "eef";
            return {
              ...node,
              data: {
                ...node.data,
                parameters: {
                  config: {
                    ...original,
                    camera_size: [256, 256],
                    control_hz: 20,
                    cameras:
                      model.adapter === "lerobot-libero"
                        ? ["agentview", "robot0_eye_in_hand"]
                        : original.cameras,
                    kwargs,
                  },
                },
              },
            };
          }
          return node;
        }),
      );
      return;
    }
    if (
      selectNode?.data.kind === "adapter" &&
      typeof changes.experimental_transfer === "boolean" &&
      catalog
    ) {
      const taskId = graph.edges.find(
        (edge) => edge.target === selected && edge.target_port === "task",
      )?.source;
      setNodes((previous) =>
        previous.map((node) => {
          if (node.id === selected)
            return {
              ...node,
              data: {
                ...node.data,
                parameters: { ...node.data.parameters, ...changes },
              },
            };
          if (node.id === taskId) {
            const config = (node.data.parameters.config ??
              catalog.presets.find((p) => p.id === node.data.parameters.preset)
                ?.config ??
              {}) as Parameters;
            const kwargs = { ...((config.kwargs ?? {}) as Parameters) };
            if (
              changes.experimental_transfer &&
              config.backend === "robosuite"
            ) {
              kwargs.policy_profile = "libero-osc";
              kwargs.state_mode = "eef";
            } else delete kwargs.policy_profile;
            return {
              ...node,
              data: {
                ...node.data,
                parameters: { config: { ...config, kwargs } },
              },
            };
          }
          return node;
        }),
      );
      return;
    }
    const context = taskGoal(graph, selected ?? undefined);
    const nextPreset = catalog?.presets.find(
      (value) => value.id === changes.preset,
    );
    const nextConfig = changes.config as Parameters | undefined;
    const replaceExample =
      selectNode?.data.kind === "task" &&
      context.goal &&
      (nextPreset || nextConfig) &&
      context.text === nativeGoal(context.goal.id);
    setNodes((previous) =>
      previous.map((n) =>
        n.id === selected
          ? {
              ...n,
              data: {
                ...n.data,
                parameters: { ...n.data.parameters, ...changes },
              },
            }
          : replaceExample && n.id === context.goal?.id
            ? {
                ...n,
                data: {
                  ...n.data,
                  parameters: {
                    ...n.data.parameters,
                    text:
                      nextPreset?.config.instruction ??
                      nextConfig?.instruction ??
                      context.text,
                  },
                },
              }
            : n,
      ),
    );
  };
  const updateGoal = (id: string, text: string) => {
    remember();
    setNodes((previous) =>
      previous.map((node) =>
        node.id === id
          ? {
              ...node,
              data: {
                ...node.data,
                parameters: { ...node.data.parameters, text },
              },
            }
          : node,
      ),
    );
    setSelected(id);
    setSidebarTab("settings");
  };
  const addNode = (kind: string) => {
    if (!catalog) return;
    remember();
    clearResult();
    const id = `${kind}-${crypto.randomUUID().slice(0, 8)}`;
    const parameters: Parameters =
      kind === "task"
        ? { preset: "ur5e-lift" }
        : kind === "goal"
          ? { text: "Pick up the object and place it at the target." }
          : kind === "policy"
            ? { kind: "motion" }
            : kind === "rollout"
              ? { steps: 400, seeds: [0] }
              : kind === "dataset"
                ? { videos: false }
                : kind === "model"
                  ? { recipe: "openvla-libero-spatial", device: "cuda" }
                  : kind === "adapter"
                    ? { profile: "auto" }
                    : kind === "planner"
                      ? { provider: "manual", budget: 400, images: false }
                      : {};
    setNodes((previous) => [
      ...previous,
      {
        id,
        type: "workflow",
        position: {
          x: 80 + (previous.length % 3) * 310,
          y: 70 + Math.floor(previous.length / 3) * 210,
        },
        data: {
          kind,
          definition: catalog.nodes[kind],
          parameters,
          subtitle: "",
        },
      },
    ]);
    setSelected(id);
    setSidebarTab("settings");
  };
  const validConnection = (connection: Connection | Edge) =>
    connection.source !== connection.target &&
    !!connection.sourceHandle &&
    connection.sourceHandle === connection.targetHandle &&
    !edges.some(
      (e) =>
        e.target === connection.target &&
        e.targetHandle === connection.targetHandle,
    );
  const connect = (connection: Connection) => {
    if (!validConnection(connection)) return;
    remember();
    clearResult();
    setEdges((previous) =>
      addEdge({ ...connection, type: "smoothstep" }, previous),
    );
  };
  const nativeGoal = (goalId: string) => {
    const task = graph.nodes.find(
      (node) =>
        node.type === "task" && taskGoal(graph, node.id).goal?.id === goalId,
    );
    if (!task) {
      const sample = graph.nodes.find((node) => node.type === "sample");
      const preset =
        sample?.parameters.sample === "openvla"
          ? "openvla-libero"
          : "ur5e-lift";
      return sample
        ? String(
            catalog?.presets.find((value) => value.id === preset)?.config
              .instruction ?? "",
          )
        : "";
    }
    const recordedTask = job?.graph.nodes.find((node) => node.id === task.id);
    const observed =
      JSON.stringify(recordedTask?.parameters) ===
      JSON.stringify(task.parameters)
        ? job?.nodes[task.id]?.progress?.instruction
        : undefined;
    const config = (task.parameters.config ??
      catalog?.presets.find((value) => value.id === task.parameters.preset)
        ?.config ??
      {}) as Parameters;
    return observed || String(config.instruction ?? "");
  };
  const decoratedNodes = nodes.map((node) => {
    const p = node.data.parameters;
    let subtitle = "";
    if (node.data.kind === "task")
      subtitle = p.config
        ? "Custom simulation task"
        : (catalog?.presets.find((v) => v.id === p.preset)?.name ??
          "Choose a task");
    else if (node.data.kind === "goal")
      subtitle = String(p.text || "Enter your goal");
    else if (node.data.kind === "policy")
      subtitle =
        p.kind === "python"
          ? String(p.factory || "Your Python policy")
          : p.kind === "process"
            ? "Local VLA / WMA model process"
            : p.kind === "lerobot"
              ? "LeRobot checkpoint"
              : p.kind === "release"
                ? "Verified native model release"
                : p.kind === "random"
                  ? "Random actions · baseline"
                  : p.kind === "motion"
                    ? "Motion check · ignores goal"
                    : "Zero actions · baseline";
    else if (node.data.kind === "rollout")
      subtitle = `${p.steps ?? 400} steps · ${(p.seeds as number[] | undefined)?.length ?? 1} seed(s)`;
    else if (node.data.kind === "sample")
      subtitle =
        p.sample === "openvla"
          ? "Recorded OpenVLA · native task success"
          : "Recorded UR5e · no simulator needed";
    else if (node.data.kind === "selection")
      subtitle = "Curated episodes · pinned source hashes";
    else if (node.data.kind === "report")
      subtitle = "RGB playback + state + actions";
    else if (node.data.kind === "planner")
      subtitle = `${String(p.provider ?? "manual")} · ${p.images ? "task + camera frames" : "task text only"}`;
    else if (node.data.kind === "model")
      subtitle = "Hugging Face / local checkpoint";
    else if (node.data.kind === "adapter")
      subtitle = p.experimental_transfer
        ? "Experimental native OSC transfer"
        : "Declared observations → native robot actions";
    else if (node.data.kind === "viewer")
      subtitle = "Native robot scene and cameras";
    else subtitle = "Aligned frames · local export";
    const execution = job?.nodes[node.id];
    const edited =
      node.data.kind === "goal" &&
      !!job &&
      job.graph.nodes.find((value) => value.id === node.id)?.parameters.text !==
        p.text;
    const status = edited ? "edited" : execution?.status;
    const elapsed = execution?.started_at
      ? formatElapsed(Math.max(0, now / 1000 - execution.started_at))
      : "0s";
    const executionLabel =
      status === "running"
        ? `Running · ${elapsed}`
        : ((
            {
              succeeded: "Complete",
              failed: "Failed",
              queued: "Waiting",
              blocked: "Blocked",
              cancelled: "Cancelled",
              skipped: "Skipped",
              interrupted: "Interrupted",
              edited: graph.nodes.some((value) => value.type === "rollout")
                ? "Edited · next run"
                : "Edited draft",
            } as Record<string, string>
          )[status ?? ""] ?? "Ready");
    const executionDetail =
      status === "running"
        ? progressText(execution?.progress) || execution?.message || "Working"
        : status === "failed"
          ? execution?.message
          : "";
    return {
      ...node,
      selected: node.id === selected,
      data: {
        ...node.data,
        subtitle,
        status,
        executionLabel,
        executionDetail,
        onGoalChange:
          node.data.kind === "goal"
            ? (text: string) => updateGoal(node.id, text)
            : undefined,
        onUseTaskGoal:
          node.data.kind === "goal" && nativeGoal(node.id)
            ? () => updateGoal(node.id, nativeGoal(node.id))
            : undefined,
      },
    };
  });

  if (!catalog)
    return (
      <div className={styles.loading}>
        <strong>RoboGoGoGo</strong>
        <p>{error || "Opening your workspace…"}</p>
        {error && (
          <button onClick={() => window.location.reload()}>Retry</button>
        )}
      </div>
    );

  const editTaskGoal = (taskId: string) => {
    const context = taskGoal(graph, taskId);
    if (
      !context.policy ||
      !["policy", "adapter"].includes(context.policy.type)
    ) {
      setNotice(
        "Connect a policy and simulation to this environment before setting a custom goal.",
      );
      return;
    }
    if (context.goal) {
      setSelected(context.goal.id);
      setSidebarTab("settings");
      requestAnimationFrame(() => goalInputRef.current?.focus());
      return;
    }
    const task = graph.nodes.find((node) => node.id === taskId);
    const config = (task?.parameters.config ??
      catalog.presets.find((value) => value.id === task?.parameters.preset)
        ?.config ??
      {}) as Parameters;
    const id = `goal-${crypto.randomUUID().slice(0, 8)}`;
    remember();
    setNodes((previous) => [
      ...previous,
      {
        id,
        type: "workflow",
        position: {
          x: Math.max(20, context.policy!.position.x - 310),
          y: context.policy!.position.y + 240,
        },
        data: {
          kind: "goal",
          definition: catalog.nodes.goal,
          parameters: {
            text: context.text || String(config.instruction ?? ""),
          },
          subtitle: "Your goal",
        },
      },
    ]);
    setEdges((previous) =>
      addEdge(
        {
          id: `${id}-goal-${context.policy!.id}`,
          source: id,
          sourceHandle: "goal",
          target: context.policy!.id,
          targetHandle: "goal",
          type: "smoothstep",
        },
        previous,
      ),
    );
    setSelected(id);
    setSidebarTab("settings");
    setFitKey((value) => value + 1);
    requestAnimationFrame(() => goalInputRef.current?.focus());
  };

  const selectPreset = (preset: string) => {
    if (active) return;
    const scene = catalog.presets.find((value) => value.id === preset);
    if (!scene) return;
    const environmentParameters = scene.package
      ? { config: scene.config, package: scene.package }
      : { preset };
    remember();
    clearResult();
    setError("");
    const existing = nodes.find((n) => n.data.kind === "task");
    const workflowName =
      (scene.config.task === "PickSingleYCB-v1"
        ? "YCB object placement"
        : scene.name) + " workflow";
    const hasAdapter = nodes.some((n) => n.data.kind === "adapter");
    const compatible =
      scene.config.backend === "libero" &&
      String(scene.config.task).startsWith("libero_spatial/") &&
      JSON.stringify(scene.config.camera_size) === "[256,256]";
    const context = taskGoal(graph, existing?.id);
    if (
      preset === "openvla-libero" &&
      !hasAdapter &&
      (!context.policy ||
        ["motion", "zero", "random"].includes(
          String(context.policy.parameters.kind),
        ))
    ) {
      const goal =
        context.goal && context.text !== nativeGoal(context.goal.id)
          ? context.text
          : String(scene.config.instruction ?? "");
      loadGraph(openVlaWorkflow(catalog, scene.config, goal), catalog);
      return;
    }
    if (!existing || (hasAdapter && !compatible)) {
      const base = structuredClone(
        catalog.templates.find((t) => t.id === "policy")!.graph,
      );
      base.name = workflowName;
      base.nodes.find((n) => n.type === "task")!.parameters =
        environmentParameters;
      base.nodes.find((n) => n.type === "goal")!.parameters.text =
        context.goal && context.text !== nativeGoal(context.goal.id)
          ? context.text
          : scene.config.instruction;
      loadGraph(base, catalog);
      setNotice(
        `Loaded ${scene.name} with a scripted motion check. Choose a compatible Python or LeRobot policy to follow your goal.`,
      );
    } else {
      const context = taskGoal(graph, existing.id);
      const replaceExample =
        context.goal && context.text === nativeGoal(context.goal.id);
      const previousScene = catalog.presets.find(
        (value) => value.id === existing.data.parameters.preset,
      );
      if (
        name === previousScene?.name + " workflow" ||
        name === "Test a robot policy" ||
        name === "Check robot motion or connect your policy" ||
        name === "YCB object placement workflow"
      )
        setName(workflowName);
      setNodes((previous) =>
        previous.map((n) =>
          n.id === existing.id
            ? { ...n, data: { ...n.data, parameters: environmentParameters } }
            : replaceExample && n.id === context.goal?.id
              ? {
                  ...n,
                  data: {
                    ...n.data,
                    parameters: {
                      ...n.data.parameters,
                      text: scene.config.instruction,
                    },
                  },
                }
              : n,
        ),
      );
      setSelected(existing.id);
      setSidebarTab("settings");
    }
  };

  const selectControl = (kind: "motion" | "openvla" | "configure") => {
    if (active) return;
    const task = graph.nodes.find((node) => node.type === "task");
    const context = taskGoal(graph, task?.id);
    if (kind === "configure") {
      setSelected(context.policy?.id ?? null);
      setSidebarTab("settings");
      return;
    }
    remember();
    if (kind === "openvla" && task) {
      const config = (task.parameters.config ??
        catalog.presets.find((value) => value.id === task.parameters.preset)
          ?.config ??
        {}) as Parameters;
      clearResult();
      loadGraph(openVlaWorkflow(catalog, config, context.text), catalog);
    } else if (kind === "motion" && context.policy?.type === "policy") {
      setNodes((previous) =>
        previous.map((node) =>
          node.id === context.policy?.id
            ? {
                ...node,
                data: {
                  ...node.data,
                  parameters: { ...node.data.parameters, kind: "motion" },
                },
              }
            : node,
        ),
      );
      setSelected(context.policy.id);
      setSidebarTab("settings");
    }
  };

  const closeLibrary = () => {
    setShowLibrary(false);
    if (window.location.hash === "#library") {
      window.history.replaceState(
        null,
        "",
        window.location.pathname + window.location.search,
      );
      window.dispatchEvent(new HashChangeEvent("hashchange"));
    }
  };

  return (
    <div className={styles.app}>
      {showLibrary && (
        <SceneLibrary
          catalog={catalog}
          onSelect={selectPreset}
          onChooseTemplate={(preset) => {
            if (active) return;
            closeLibrary();
            setTemplateEnvironment({ parameters: { preset } });
          }}
          onClose={closeLibrary}
          selectionDisabled={active}
        />
      )}
      {templateEnvironment && (
        <EnvironmentTemplates
          {...templateEnvironment}
          onClose={() => setTemplateEnvironment(null)}
          onSelect={(value) => {
            if (active) return;
            remember();
            clearResult();
            loadGraph(value, catalog);
            setTemplateEnvironment(null);
            if (window.location.hash) {
              window.history.replaceState(
                null,
                "",
                window.location.pathname + window.location.search,
              );
              window.dispatchEvent(new HashChangeEvent("hashchange"));
            }
            setNotice(
              "Compatible setup loaded. Review the goal and settings, then run when ready.",
            );
          }}
        />
      )}
      <div className={styles.workspace}>
        <aside className={styles.settings} aria-label="Workflow settings">
          <div className={styles.workflowName}>
            <input
              aria-label="Workflow name"
              title={name}
              value={name}
              onChange={(e) => setName(e.target.value)}
              maxLength={120}
            />
            <span className={styles.saved}>
              {savedDraft?.json === graphJson
                ? "Link saved in this workspace"
                : "Draft saved in this browser"}
            </span>
          </div>

          <div className={styles.setupButtons}>
            {" "}
            <button
              onClick={() => {
                window.location.hash = "library";
                setShowLibrary(true);
              }}
            >
              <Box size={15} /> Robots & assets
            </button>
            <button
              onClick={async () => {
                setShowRuntimes((v) => !v);
                try {
                  setRuntimes(await api("/runtimes"));
                } catch (e) {
                  setError((e as Error).message);
                }
              }}
            >
              <Settings2 size={15} /> Environments
            </button>
          </div>
          <div
            className={styles.sidebarTabs}
            role="tablist"
            aria-label="Workflow sidebar"
          >
            {(
              [
                ["settings", "Settings"],
                ["workflows", "Templates"],
                ["nodes", "Nodes"],
                ["runs", "Runs"],
              ] as const
            ).map(([value, label]) => (
              <button
                key={value}
                role="tab"
                aria-selected={sidebarTab === value}
                aria-controls={`sidebar-${value}`}
                id={`tab-${value}`}
                onClick={() => setSidebarTab(value)}
              >
                {label}
              </button>
            ))}
          </div>
          <div
            className={styles.sidebarContent}
            role="tabpanel"
            id={`sidebar-${sidebarTab}`}
            aria-labelledby={`tab-${sidebarTab}`}
          >
            {sidebarTab === "settings" && (
              <>
                <label className={styles.field}>
                  Configure node
                  <select
                    aria-label="Configure node"
                    value={selected ?? ""}
                    onChange={(event) =>
                      setSelected(event.target.value || null)
                    }
                  >
                    <option value="">Select a node</option>
                    {graph.nodes.map((node) => (
                      <option key={node.id} value={node.id}>
                        {catalog.nodes[node.type].name} · {node.id}
                      </option>
                    ))}
                  </select>
                </label>{" "}
                <section
                  className={styles.inspector}
                  aria-label="Node settings"
                >
                  <div className={styles.sideTitle}>NODE SETTINGS</div>
                  {selectNode ? (
                    <>
                      <h2>{catalog.nodes[selectNode.data.kind].name}</h2>
                      <p className={styles.nodeId}>{selectNode.id}</p>
                      <NodeSettings
                        node={graph.nodes.find((n) => n.id === selected)!}
                        catalog={catalog}
                        update={
                          selectNode.data.kind === "goal"
                            ? (changes) =>
                                updateGoal(
                                  selectNode.id,
                                  String(changes.text ?? ""),
                                )
                            : updateParams
                        }
                        onEditGoal={() => editTaskGoal(selectNode.id)}
                        goalText={taskGoal(graph, selectNode.id).text}
                        goalInputRef={goalInputRef}
                        nativeGoalText={nativeGoal(selectNode.id)}
                        recordedOnly={
                          graph.nodes.some((node) => node.type === "sample") &&
                          !graph.nodes.some((node) => node.type === "rollout")
                        }
                        goalControl={(() => {
                          const targetId = graph.edges.find(
                            (edge) =>
                              edge.source === selectNode.id &&
                              edge.target_port === "goal",
                          )?.target;
                          const target = graph.nodes.find(
                            (node) => node.id === targetId,
                          );
                          return target?.type === "adapter"
                            ? modelControlKind(
                                catalog.models.find(
                                  (m) =>
                                    m.id ===
                                    graph.nodes.find(
                                      (n) =>
                                        n.id ===
                                        graph.edges.find(
                                          (e) =>
                                            e.target === target.id &&
                                            e.target_port === "model",
                                        )?.source,
                                    )?.parameters.recipe,
                                )?.runtime,
                              )
                            : (target?.parameters.kind as string | undefined);
                        })()}
                      />
                      {selectNode.data.kind === "planner" &&
                        selectedRun?.artifacts
                          .filter(
                            (artifact) =>
                              artifact.label === "Instruction plan and usage",
                          )
                          .map((artifact) => (
                            <PlanPreview
                              key={artifact.url}
                              url={artifact.url}
                            />
                          ))}
                      {selectedRun && (
                        <div className={styles.result}>
                          <strong>{selectedRun.status}</strong>
                          <p>{selectedRun.message}</p>
                          {selectedRun.artifacts.map((a) =>
                            a.kind === "report" ? (
                              <button key={a.url} onClick={() => setPreview(a)}>
                                <Film size={15} /> Open playback
                              </button>
                            ) : (
                              <a
                                key={a.url}
                                href={a.url}
                                target="_blank"
                                rel="noreferrer"
                              >
                                <Download size={14} />
                                {a.label}
                              </a>
                            ),
                          )}
                        </div>
                      )}
                      <button
                        className={styles.delete}
                        onClick={() => {
                          remember();
                          setNodes((v) => v.filter((n) => n.id !== selected));
                          setEdges((v) =>
                            v.filter(
                              (e) =>
                                e.source !== selected && e.target !== selected,
                            ),
                          );
                          setSelected(null);
                          clearResult();
                        }}
                      >
                        <Trash2 size={14} /> Remove node
                      </button>
                    </>
                  ) : (
                    <div className={styles.inspectorEmpty}>
                      <Settings2 size={28} />
                      <h2>Build your experiment</h2>
                      <p>
                        Select a node to choose a robot, configure your policy,
                        or set rollout seeds.
                      </p>
                      <ol>
                        <li>Choose a starter workflow.</li>
                        <li>Edit nodes and connect ports.</li>
                        <li>Run and inspect the outputs.</li>
                      </ol>
                      <p>
                        Zero and random policies check the pipeline; they do not
                        demonstrate task-solving performance.
                      </p>
                    </div>
                  )}
                </section>
              </>
            )}
            {sidebarTab === "workflows" && (
              <>
                <div className={styles.sideTitle}>CHOOSE A TEMPLATE</div>
                <p className={styles.help}>
                  Load a starting setup, then review its settings on the canvas.
                </p>
                {templateSections(catalog.templates).map((section) => (
                  <section
                    key={section.title}
                    className={styles.templateSection}
                  >
                    <h3>{section.title}</h3>
                    <div className={styles.templates}>
                      {section.templates.map((template) => (
                        <button
                          key={template.id}
                          onClick={() => {
                            remember();
                            clearResult();
                            loadGraph(template.graph, catalog);
                          }}
                        >
                          <strong>{template.graph.name}</strong>
                          <span>
                            {template.behavior ?? template.description}
                          </span>
                          {template.requirements && (
                            <small>{template.requirements}</small>
                          )}
                        </button>
                      ))}
                    </div>
                  </section>
                ))}
              </>
            )}
            {sidebarTab === "nodes" && (
              <>
                {" "}
                <div className={styles.sideTitle}>
                  ADD A NODE <span>Click to place</span>
                </div>
                <div className={styles.nodeLibrary}>
                  {Object.entries(catalog.nodes).map(([kind, definition]) => {
                    const Icon = ICONS[kind] ?? Box;
                    return (
                      <button key={kind} onClick={() => addNode(kind)}>
                        <Icon size={18} color={definition.color} />
                        <span>{definition.name}</span>
                        <Plus size={14} />
                      </button>
                    );
                  })}
                </div>
              </>
            )}
            {sidebarTab === "runs" && (
              <>
                <a href="/compare/" className={styles.compareLink}>
                  Compare policy runs ↗
                </a>{" "}
                <div className={styles.recent}>
                  <div className={styles.sideTitle}>
                    RECENT RUNS{" "}
                    <button
                      title="Refresh runs"
                      onClick={() =>
                        api<Job[]>("/jobs")
                          .then(setJobs)
                          .catch((e) => setError(e.message))
                      }
                    >
                      <RotateCcw size={13} />
                    </button>
                  </div>
                  {jobs.length ? (
                    jobs.slice(0, 12).map((value) => (
                      <button
                        key={value.id}
                        className={job?.id === value.id ? styles.activeRun : ""}
                        onClick={() => {
                          loadGraph(value.graph, catalog);
                          setJob(value);
                          setShowLog(ACTIVE.includes(value.status));
                        }}
                      >
                        <span
                          className={`${styles.nodeStatus} ${styles[value.status] ?? ""}`}
                        />
                        <span>
                          {value.name}
                          <small>
                            {new Date(value.created_at * 1000).toLocaleString()}
                          </small>
                        </span>
                      </button>
                    ))
                  ) : (
                    <p>Your runs and outputs will appear here.</p>
                  )}
                </div>
              </>
            )}
          </div>
        </aside>
        <main className={styles.main}>
          <div className={styles.toolbar}>
            <div className={styles.graphTitle}>
              <strong>Workflow graph</strong>
              <span>
                {nodes.length} nodes · {edges.length} connections
              </span>
            </div>
            <div className={styles.tools}>
              <button
                title="Undo edit"
                disabled={!history.length}
                onClick={() => {
                  const previous = history.at(-1);
                  if (previous) {
                    loadGraph(previous, catalog);
                    setHistory((v) => v.slice(0, -1));
                    clearResult();
                  }
                }}
              >
                <RotateCcw size={15} />
              </button>
              <button
                onClick={() => exportGraph(graph)}
                title="Export workflow JSON"
              >
                <Download size={16} />
              </button>
              <button
                onClick={() => inputRef.current?.click()}
                title="Import workflow JSON"
              >
                <Upload size={16} />
              </button>
              <button onClick={validate}>
                <Check size={15} /> Validate
              </button>
              <button
                className={styles.runButton}
                disabled={active}
                onClick={() => void run()}
              >
                <Play size={15} fill="currentColor" />
                {active ? "Running…" : runMode.runLabel}
              </button>
            </div>
          </div>
          <input
            hidden
            ref={inputRef}
            type="file"
            accept="application/json,.json"
            onChange={async (e) => {
              const file = e.target.files?.[0];
              if (!file) return;
              try {
                if (file.size > 1024 * 1024)
                  throw new Error("Workflow exceeds 1 MB");
                const value = JSON.parse(await file.text()) as Graph;
                await api("/validate", value);
                remember();
                loadGraph(value, catalog);
                clearResult();
                setNotice(
                  "Workflow imported. Review its settings before running.",
                );
              } catch (err) {
                setError((err as Error).message);
              } finally {
                e.target.value = "";
              }
            }}
          />
          {(error || notice) && (
            <div
              role={error ? "alert" : "status"}
              className={`${styles.banner} ${error ? styles.error : ""}`}
            >
              <span>{error || notice}</span>
              <button
                aria-label="Dismiss message"
                onClick={() => {
                  setError("");
                  setNotice("");
                }}
              >
                <X size={15} />
              </button>
            </div>
          )}
          {runMode.hasBaseline && (
            <section className={styles.runScope} aria-label="Run purpose">
              <div>
                <strong>
                  {runMode.baselineOnly
                    ? "Movement and recording check"
                    : "This workflow includes baseline controls"}
                </strong>
                <p>
                  {runMode.baselineOnly
                    ? "No task-solving policy is connected. These controls test movement and recording and ignore your goal."
                    : "Motion, random and zero controllers ignore goal text. Inspect each simulation's connected policy."}
                </p>
              </div>
              <a href="/models/">
                Choose a trained policy and its supported environment
              </a>
            </section>
          )}
          {!!budgetAdvice.length && (
            <section
              className={styles.runScope}
              aria-label="Policy evaluation budget"
            >
              <div>
                <strong>{budgetAdvice[0].name} evaluation budget</strong>
                <p>
                  Current cap: {budgetAdvice[0].current} steps. The publisher
                  used {budgetAdvice[0].published}. Some initial states need
                  more than 400 steps to finish assembly. The default remains
                  400.
                </p>
              </div>
              <button
                disabled={active}
                onClick={() => {
                  remember();
                  clearResult();
                  setNodes((previous) =>
                    previous.map((node) => {
                      const advice = budgetAdvice.find(
                        (value) => value.node === node.id,
                      );
                      return advice
                        ? {
                            ...node,
                            data: {
                              ...node.data,
                              parameters: {
                                ...node.data.parameters,
                                steps: advice.published,
                              },
                            },
                          }
                        : node;
                    }),
                  );
                }}
              >
                Use {budgetAdvice[0].published} steps
              </button>
            </section>
          )}
          <div className={styles.canvas} data-testid="workflow-canvas">
            <ReactFlow
              key={fitKey}
              nodes={decoratedNodes}
              edges={edges.map((edge) => {
                const sourceStatus = decoratedNodes.find(
                  (node) => node.id === edge.source,
                )?.data.status;
                const targetStatus = job?.nodes[edge.target]?.status;
                const liveEdge =
                  targetStatus === "running" && sourceStatus === "succeeded";
                return {
                  ...edge,
                  animated: liveEdge,
                  style: {
                    stroke: liveEdge
                      ? "var(--accent)"
                      : sourceStatus === "succeeded" &&
                          targetStatus === "succeeded"
                        ? "var(--success)"
                        : "var(--text-dim)",
                    strokeWidth: liveEdge ? 3 : 2,
                  },
                };
              })}
              nodeTypes={nodeTypes}
              onNodesChange={onNodesChange}
              onEdgesChange={onEdgesChange}
              onConnect={connect}
              isValidConnection={validConnection}
              onNodeClick={(_, node) => {
                setSelected(node.id);
                setSidebarTab("settings");
              }}
              onPaneClick={() => setSelected(null)}
              fitView
              fitViewOptions={{ padding: 40, maxZoom: 1 }}
              minZoom={0.25}
              maxZoom={1.7}
              forceColorMode="dark"
              deleteKeyCode={["Backspace", "Delete"]}
              defaultEdgeOptions={{
                style: { stroke: "var(--stroke-strong)", strokeWidth: 2 },
              }}
            >
              <Background color="var(--stroke)" gap={22} size={1.2} />
              <Controls
                showInteractive={false}
                fitViewOptions={{ padding: 40, maxZoom: 1 }}
              />
              <MiniMap
                nodeColor="var(--text-dim)"
                maskColor="rgba(15,17,22,.8)"
              />
            </ReactFlow>
            <div className={styles.canvasHint}>
              Drag nodes to arrange · connect matching ports · select a node to
              configure
            </div>
          </div>
          <section className={styles.runPanel} aria-label="Run outputs">
            <div className={styles.runHeading}>
              <strong>
                {job ? (
                  <>
                    <span
                      className={`${styles.nodeStatus} ${styles[job.status] ?? ""}`}
                    />
                    {job.name} <small>{job.status}</small>
                  </>
                ) : (
                  "From a graph to a real robot experiment"
                )}
              </strong>
              <div>
                {job && (
                  <button onClick={() => setShowLog((v) => !v)}>
                    {showLog ? "Hide log" : "Show log"}{" "}
                    <ChevronDown size={14} />
                  </button>
                )}
                {job && ACTIVE.includes(job.status) && (
                  <button
                    onClick={() =>
                      api<Job>(`/jobs/${job.id}/cancel`, {})
                        .then(setJob)
                        .catch((e) => setError(e.message))
                    }
                  >
                    <Square size={13} /> Cancel
                  </button>
                )}
              </div>
            </div>
            {job?.error && (
              <p className={styles.runError} role="alert">
                {job.error}
              </p>
            )}
            {job &&
              ACTIVE.includes(job.status) &&
              (() => {
                const running = Object.values(job.nodes).find(
                  (node) => node.status === "running",
                );
                const done = Object.values(job.nodes).filter((node) =>
                  ["succeeded", "skipped"].includes(node.status),
                ).length;
                const total = Object.keys(job.nodes).length;
                const since =
                  running?.phase_started_at ??
                  running?.started_at ??
                  job.created_at;
                return (
                  <div
                    className={styles.runProgress}
                    role="status"
                    aria-label="Workflow progress"
                  >
                    <LoaderCircle size={19} className={styles.spin} />
                    <div>
                      <strong>
                        {job.status === "queued"
                          ? "Queued — waiting for the current run"
                          : running?.message || "Starting workflow"}
                      </strong>
                      <span aria-live="off">
                        {formatElapsed(Math.max(0, now / 1000 - since))} in this
                        stage · {done}/{total} nodes complete
                        {progressText(running?.progress)
                          ? ` · ${progressText(running?.progress)}`
                          : ""}
                      </span>
                      <progress
                        aria-label="Workflow nodes completed"
                        max={total || 1}
                        value={done}
                      />
                    </div>
                  </div>
                );
              })()}
            {showLog && (
              <>
                <div className={styles.logHeading}>
                  <span>
                    {job && ACTIVE.includes(job.status)
                      ? "LIVE LOG · refreshes every 1.5s"
                      : "RUN LOG"}
                  </span>
                  <button
                    onClick={() => {
                      followLog.current = true;
                      if (logRef.current)
                        logRef.current.scrollTop = logRef.current.scrollHeight;
                    }}
                  >
                    Jump to latest
                  </button>
                </div>
                <pre
                  className={styles.log}
                  ref={logRef}
                  aria-label="Run log output"
                  onScroll={(event) => {
                    const element = event.currentTarget;
                    followLog.current =
                      element.scrollHeight -
                        element.scrollTop -
                        element.clientHeight <
                      400;
                  }}
                >
                  {log ||
                    (job && ACTIVE.includes(job.status)
                      ? "Process is starting. Installation, simulator initialization and model loading can take time; output will appear here automatically."
                      : "No process log was produced for this run.")}
                </pre>
              </>
            )}
            {!job && (
              <div className={styles.emptyRun}>
                <p>
                  Start with recorded data, or connect a task and policy to run
                  a fresh simulation.
                </p>
                <button
                  onClick={() => {
                    const value = catalog.templates[0].graph;
                    loadGraph(value, catalog);
                    void run(value);
                  }}
                >
                  <Film size={15} /> Try the recorded sample
                </button>
              </div>
            )}
            {job && (
              <div className={styles.outputs}>
                {Object.entries(job.nodes).map(([id, value]) => (
                  <button
                    key={id}
                    className={selected === id ? styles.activeOutput : ""}
                    onClick={() => {
                      setSelected(id);
                      setSidebarTab("settings");
                    }}
                  >
                    <span
                      className={`${styles.nodeStatus} ${styles[value.status] ?? ""}`}
                    />
                    <span>
                      <strong>
                        {catalog.nodes[
                          job.graph.nodes.find((n) => n.id === id)?.type ?? ""
                        ]?.name ?? id}
                      </strong>
                      <small>{value.message}</small>
                    </span>
                  </button>
                ))}
                {artifacts
                  .filter((a) => a.kind === "report")
                  .map((a) => (
                    <button
                      key={a.url}
                      className={styles.playbackButton}
                      onClick={() => setPreview(a)}
                    >
                      <Film size={17} /> Open playback
                    </button>
                  ))}
              </div>
            )}
          </section>
        </main>
        <aside
          className={styles.robotPanel}
          aria-label="Robot and environment panel"
        >
          <RobotScene
            catalog={catalog}
            graph={graph}
            job={job}
            onPreview={(result) => {
              setJobs((previous) => [result, ...previous]);
              setJob(result);
              setLog("");
              setShowLog(true);
              followLog.current = true;
            }}
            onSelectControl={selectControl}
            onChooseTemplate={() => {
              if (active) return;
              const task = graph.nodes.find((node) => node.type === "task");
              if (task)
                setTemplateEnvironment({
                  parameters: task.parameters,
                  goal: taskGoal(graph, task.id).text || undefined,
                });
              else {
                const sample = graph.nodes.find(
                  (node) => node.type === "sample",
                );
                if (sample)
                  setTemplateEnvironment({
                    parameters: {
                      preset:
                        sample.parameters.sample === "openvla"
                          ? "openvla-libero"
                          : "ur5e-lift",
                    },
                    goal:
                      String(
                        graph.nodes.find((node) => node.type === "goal")
                          ?.parameters.text || "",
                      ) || undefined,
                  });
              }
            }}
          />
        </aside>
      </div>
      {showRuntimes && (
        <div className={styles.environmentPanel}>
          <div className={styles.runHeading}>
            <strong>Local environments</strong>
            <button
              aria-label="Close environments"
              onClick={() => setShowRuntimes(false)}
            >
              <X size={16} />
            </button>
          </div>
          <p>
            Missing environments are installed on the first run. Large assets
            and model checkpoints can take several minutes.
          </p>
          <p>
            Workspace: <code>{catalog.workspace}</code>
          </p>
          {runtimes.length ? (
            runtimes.map((r) => (
              <div key={r.id}>
                <span>
                  {r.id}
                  {r.python && (
                    <code className={styles.runtimePython}>{r.python}</code>
                  )}
                </span>
                <strong>
                  {r.installed ? "Installed" : "Install on first use"}
                </strong>
              </div>
            ))
          ) : (
            <p>Checking environments…</p>
          )}
        </div>
      )}
      {preview && (
        <div
          className={styles.preview}
          role="dialog"
          aria-modal="true"
          aria-label="Episode playback"
        >
          <div>
            <strong>Episode playback</strong>
            <span>
              Recorded observations · playback does not control a robot
            </span>
            <a href={preview.url} target="_blank" rel="noreferrer">
              <ExternalLink size={16} /> Open separately
            </a>
            <button
              aria-label="Close playback"
              onClick={() => setPreview(null)}
            >
              <X size={20} />
            </button>
          </div>
          <iframe
            title="Recorded episode playback"
            src={preview.url}
            sandbox="allow-scripts allow-same-origin"
          />
        </div>
      )}
    </div>
  );
}

function NodeSettings({
  node,
  catalog,
  update,
  onEditGoal,
  goalText,
  goalInputRef,
  nativeGoalText,
  recordedOnly,
  goalControl,
}: {
  node: GraphNode;
  catalog: Catalog;
  update: (changes: Parameters) => void;
  onEditGoal: () => void;
  goalText: string;
  goalInputRef: RefObject<HTMLTextAreaElement | null>;
  nativeGoalText: string;
  recordedOnly: boolean;
  goalControl?: string;
}) {
  const p = node.parameters;
  const environmentInput = useRef<HTMLInputElement>(null);
  const [jsonText, setJsonText] = useState("");
  const [jsonError, setJsonError] = useState("");
  const [seedText, setSeedText] = useState("");
  useEffect(() => {
    setSeedText(((p.seeds as number[]) ?? [0]).join(", "));
  }, [node.id, p.seeds]);
  useEffect(() => {
    setJsonText(p.config ? JSON.stringify(p.config, null, 2) : "");
    setJsonError("");
  }, [node.id, p.config]);
  if (node.type === "goal")
    return (
      <>
        <label className={styles.field}>
          Your goal
          <textarea
            ref={goalInputRef}
            aria-label="Your goal"
            maxLength={1000}
            value={String(p.text ?? "")}
            placeholder="Pick up the black bowl and place it on the plate."
            onChange={(event) => update({ text: event.target.value })}
          />
        </label>
        {recordedOnly ? (
          <p className={styles.help}>
            This workflow plays an existing recording. Edit the goal freely,
            then choose a live workflow to try it with a policy. The recording
            retains its original goal.
          </p>
        ) : (
          <>
            <p className={styles.help}>
              Describe what you want the robot to do, using objects in the
              scene.
            </p>
            {nativeGoalText && (
              <button
                className={styles.resetGoal}
                onClick={() => update({ text: nativeGoalText })}
              >
                Use example goal
              </button>
            )}
            <p className={styles.help}>
              {["ufactory", "diffusion-toolhang", "sb3-panda"].includes(
                goalControl ?? "",
              )
                ? "This policy follows its native task or sampled numeric target. Goal text is retained as experiment metadata."
                : "Connect this goal to a VLA adapter or language-conditioned policy. The text is sent with observations and saved with the recording."}
            </p>
            <p className={styles.help}>
              {["ufactory", "diffusion-toolhang", "sb3-panda"].includes(
                goalControl ?? "",
              )
                ? controlSummary(goalControl).detail
                : controlSummary(goalControl).baseline
                  ? `${controlSummary(goalControl).title}. This controller ignores the goal. Select a compatible learned policy to attempt your instruction.`
                  : "The policy receives your instruction when you run. Edits apply to the next run."}
            </p>
          </>
        )}
      </>
    );
  if (node.type === "planner")
    return <PlannerSettings parameters={p} update={update} />;
  if (node.type === "model")
    return <ModelSettings catalog={catalog} parameters={p} update={update} />;
  if (node.type === "adapter")
    return (
      <>
        <label className={styles.checkbox}>
          <input
            type="checkbox"
            checked={Boolean(p.experimental_transfer)}
            onChange={(e) =>
              update({ experimental_transfer: e.target.checked })
            }
          />
          Experimental transfer to robosuite Panda OSC
        </label>
        {Boolean(p.experimental_transfer) && (
          <p className={styles.help}>
            This tests a LIBERO-trained LeRobot checkpoint in another native
            task. The adapter declares world-frame delta OSC and an 8D EEF
            observation; compatible controls do not guarantee task success.
            Other robot embodiments require their own adapter.
          </p>
        )}

        <label className={styles.field}>
          Robot conversion profile
          <select aria-label="Robot conversion profile" value="auto" disabled>
            <option value="auto">From the connected model recipe</option>
          </select>
        </label>
        <p className={styles.help}>
          Matches the native robot, camera preprocessing, action normalization
          and gripper polarity. Connect the same robot/environment to this
          adapter and the simulation.
        </p>
        <p className={styles.help}>
          Connect a Goal node to supply your instruction. Without one, the model
          uses the simulator task instruction.
        </p>
        {p.instruction !== undefined && (
          <label className={styles.field}>
            Legacy model instruction
            <textarea
              aria-label="Legacy model instruction"
              value={String(p.instruction ?? "")}
              onChange={(event) => update({ instruction: event.target.value })}
            />
            <small>A connected Goal node takes precedence.</small>
          </label>
        )}
      </>
    );
  if (node.type === "viewer")
    return (
      <p className={styles.help}>
        Shows the real native robot/environment cameras in the robot panel on
        the right of the graph. Reset creates the environment without
        downloading a model or stepping a policy.
      </p>
    );
  if (node.type === "task")
    return (
      <>
        <label className={styles.field}>
          Task preset
          <select
            aria-label="Task preset"
            value={p.config ? "custom" : String(p.preset ?? "ur5e-lift")}
            onChange={(e) => {
              if (e.target.value !== "custom") {
                const selected = catalog.presets.find(
                  (p) => p.id === e.target.value,
                );
                update(
                  selected?.package
                    ? {
                        config: selected.config,
                        preset: undefined,
                        package: selected.package,
                      }
                    : {
                        preset: e.target.value,
                        config: undefined,
                        package: undefined,
                      },
                );
              }
            }}
          >
            <option value="custom" disabled>
              Custom configuration
            </option>
            {catalog.presets.map((value) => (
              <option key={value.id} value={value.id}>
                {value.name}
              </option>
            ))}
          </select>
        </label>
        <p className={styles.help}>
          {catalog.presets.find((v) => v.id === p.preset)?.description}
        </p>
        <div className={styles.goalEditor}>
          <small>POLICY GOAL</small>
          <p>
            {goalText ||
              String(
                (
                  (p.config ??
                    catalog.presets.find((value) => value.id === p.preset)
                      ?.config ??
                    {}) as Parameters
                ).instruction ?? "Use the simulator task instruction.",
              )}
          </p>
          <button onClick={onEditGoal}>
            <Target size={14} /> Edit goal
          </button>
        </div>
        <YCBObjectSettings parameters={p} catalog={catalog} update={update} />
        <button onClick={() => environmentInput.current?.click()}>
          Import environment JSON
        </button>
        <input
          ref={environmentInput}
          type="file"
          hidden
          accept="application/json,.json"
          aria-label="Environment JSON file"
          onChange={async (event) => {
            const file = event.target.files?.[0];
            if (!file) return;
            try {
              if (file.size > 1024 * 1024)
                throw new Error("Environment configuration exceeds 1 MB");
              const config = await api<Parameters>(
                "/environment-config",
                JSON.parse(await file.text()),
              );
              update({ config, preset: undefined });
              setJsonError("");
            } catch (error) {
              setJsonError((error as Error).message);
            } finally {
              event.target.value = "";
            }
          }}
        />
        {jsonError && <p role="alert">{jsonError}</p>}

        <p className={styles.help}>
          The first run prepares this simulator locally. RoboCasa downloads
          several GB; ManiSkill RGB needs a compatible NVIDIA GPU.
        </p>
        <details className={styles.advanced}>
          <summary>Custom task configuration</summary>
          <p>Use the same TaskConfig JSON as the Python workbench.</p>
          <textarea
            aria-label="Custom task JSON"
            spellCheck={false}
            value={jsonText}
            placeholder="Paste a TaskConfig JSON object"
            onChange={(e) => setJsonText(e.target.value)}
          />
          <button
            onClick={async () => {
              try {
                const value = JSON.parse(jsonText) as unknown;
                if (!value || typeof value !== "object" || Array.isArray(value))
                  throw new Error("Use a JSON object");
                const config = await api<Parameters>(
                  "/environment-config",
                  value,
                );
                update({ config, preset: undefined });
                setJsonError("");
              } catch (e) {
                setJsonError((e as Error).message);
              }
            }}
          >
            Apply configuration
          </button>
        </details>
      </>
    );
  if (node.type === "policy")
    return (
      <>
        <label className={styles.field}>
          Policy
          <select
            aria-label="Policy"
            value={String(p.kind ?? "zero")}
            onChange={(e) => update({ kind: e.target.value })}
          >
            <option value="motion">
              Motion check · scripted movement (ignores goal)
            </option>
            <option value="zero">Zero actions · baseline</option>
            <option value="random">Random actions · baseline</option>
            <option value="python">My Python policy</option>
            <option value="process">Local VLA / WMA model process</option>
            <option value="lerobot">LeRobot checkpoint</option>
            {p.kind === "release" && (
              <option value="release">Verified native model release</option>
            )}
          </select>
        </label>
        {p.kind === "release" && (
          <p className={styles.help}>
            Source: {String(p.checkpoint)}. Files and simulation binding are
            pinned by SHA256. Manage releases on the Models page.
          </p>
        )}
        {p.kind === "process" && (
          <label className={styles.field}>
            Model process argument list
            <textarea
              rows={5}
              aria-label="Model process command"
              value={
                typeof p.command === "string"
                  ? p.command
                  : JSON.stringify(p.command ?? [], null, 2)
              }
              onChange={(e) => {
                try {
                  update({ command: JSON.parse(e.target.value) });
                } catch {
                  update({ command: e.target.value });
                }
              }}
              placeholder={'["/path/to/python", "my_model_server.py"]'}
            />
            <small>
              Use your model's own Python environment. The bridge uses
              reset/observation JSON lines and native action vectors.
              Credentials belong in the process environment.
            </small>
          </label>
        )}
        {p.kind === "python" && (
          <>
            <label className={styles.field}>
              Python factory
              <input
                placeholder="my_policy:create_policy"
                value={String(p.factory ?? "")}
                onChange={(e) => update({ factory: e.target.value })}
              />
            </label>
            <p className={styles.help}>
              Install your policy module in the simulator environment. The
              factory receives the environment specification and seed; its
              policy implements act(observation, instruction=...).
            </p>
          </>
        )}
        {p.kind === "lerobot" && (
          <>
            <label className={styles.field}>
              Checkpoint path or model ID
              <input
                value={String(p.checkpoint ?? "")}
                onChange={(e) => update({ checkpoint: e.target.value })}
              />
            </label>
            {p.contract ? (
              <details className={styles.help}>
                <summary>
                  Training dataset contract is embedded in this workflow
                </summary>
                <pre>{JSON.stringify(p.contract, null, 2)}</pre>
                <a href="/models/#import-policy">
                  Import a different checkpoint or contract
                </a>
              </details>
            ) : (
              <label className={styles.field}>
                Training dataset contract
                <input
                  placeholder="/path/to/robogogogo.json"
                  value={String(p.dataset ?? "")}
                  onChange={(e) => update({ dataset: e.target.value })}
                />
              </label>
            )}
            {typeof p.revision === "string" && (
              <p className={styles.help}>
                Pinned checkpoint commit: {p.revision}
              </p>
            )}
            <label className={styles.field}>
              Model device
              <select
                aria-label="Model device"
                value={String(p.device ?? "cpu")}
                onChange={(e) => update({ device: e.target.value })}
              >
                <option value="cpu">CPU</option>
                <option value="cuda">CUDA GPU</option>
              </select>
            </label>
            <p className={styles.help}>
              Uses the checkpoint’s saved processors and verifies its
              robot/action contract. Referenced remote checkpoints may download
              model weights.
            </p>
          </>
        )}
        {["motion", "zero", "random", undefined].includes(
          p.kind as string | undefined,
        ) && (
          <p className={styles.help}>
            {controlSummary(p.kind as string | undefined).detail} Choose a
            Python policy, LeRobot checkpoint or the compatible OpenVLA workflow
            to follow language instructions.
          </p>
        )}
      </>
    );
  if (node.type === "rollout")
    return (
      <>
        <label className={styles.field}>
          Steps per episode
          <input
            type="number"
            min={1}
            max={10000}
            value={Number(p.steps ?? 400)}
            onChange={(e) => update({ steps: Number(e.target.value) })}
          />
        </label>
        <label className={styles.field}>
          Seeds, separated by commas
          <input
            value={seedText}
            onChange={(e) => setSeedText(e.target.value)}
            onBlur={() =>
              update({
                seeds: seedText
                  .split(",")
                  .map((v) => v.trim())
                  .filter(Boolean)
                  .map(Number),
              })
            }
          />
        </label>
        <p className={styles.help}>
          Each seed produces its own episode with RGB, robot state, actions,
          native outcomes and provenance. Existing results are preserved.
        </p>
      </>
    );
  if (node.type === "selection")
    return (
      <>
        <label className={styles.field}>
          Saved selection ID
          <input
            value={String(p.selection ?? "")}
            onChange={(e) => update({ selection: e.target.value })}
          />
        </label>
        <p className={styles.help}>
          Source recordings are checked against the immutable selection hashes
          before export.
        </p>
        <a href="/datasets/">Curate and export saved episodes</a>
      </>
    );
  if (node.type === "sample")
    return (
      <>
        <label className={styles.field}>
          Recorded demonstration
          <select
            aria-label="Recorded demonstration"
            value={String(p.sample ?? "ur5e")}
            onChange={(e) => update({ sample: e.target.value })}
          >
            <option value="ur5e">UR5e · zero-control pipeline check</option>
            <option value="openvla">OpenVLA · successful LIBERO rollout</option>
          </select>
        </label>
        <p className={styles.help}>
          Actual recorded simulator data. The OpenVLA example reached its native
          task goal after 86 actions in one recorded trial. Playback requires no
          model download or GPU and is not a fresh inference run.
        </p>
      </>
    );
  if (node.type === "report")
    return (
      <p className={styles.help}>
        Creates an offline inspector with camera playback, state traces, actions
        and episode metadata. Open it from the node’s output after running.
      </p>
    );
  return (
    <>
      <label className={styles.checkbox}>
        <input
          type="checkbox"
          checked={!!p.videos}
          onChange={(e) => update({ videos: e.target.checked })}
        />
        Encode camera videos
      </label>
      <p className={styles.help}>
        Exports through the official LeRobot SDK. Current and next observations
        stay aligned with actions. Dataset files stay local; nothing is
        uploaded.
      </p>
    </>
  );
}

export default function WorkflowEditor() {
  return (
    <ReactFlowProvider>
      <Editor />
    </ReactFlowProvider>
  );
}

function YCBObjectSettings({
  parameters,
  catalog,
  update,
}: {
  parameters: Parameters;
  catalog: Catalog;
  update: (changes: Parameters) => void;
}) {
  const config = (parameters.config ??
    catalog.presets.find((value) => value.id === parameters.preset)?.config ??
    {}) as Parameters;
  if (config.backend !== "maniskill" || config.task !== "PickSingleYCB-v1")
    return null;
  const kwargs = (config.kwargs ?? {}) as Parameters;
  const ids = (parameters.asset_ids ?? kwargs.asset_ids ?? []) as string[];
  const generic = catalog.presets.find(
    (value) =>
      value.config.backend === "maniskill" &&
      value.config.task === "PickSingleYCB-v1" &&
      JSON.stringify(value.config.robots) === JSON.stringify(config.robots) &&
      !((value.config.kwargs ?? {}) as Parameters).asset_ids,
  );
  return (
    <>
      <label className={styles.field}>
        YCB object
        <select
          aria-label="YCB object"
          value={ids.length === 1 ? ids[0] : ids.length ? "subset" : ""}
          onChange={(event) =>
            update({
              asset_ids: event.target.value ? [event.target.value] : [],
              ...(!parameters.config && generic ? { preset: generic.id } : {}),
            })
          }
        >
          <option value="">Sample any supported object by seed</option>
          {ids.length > 1 && (
            <option value="subset" disabled>
              Custom object subset
            </option>
          )}
          {catalog.ycb_objects.map((value) => (
            <option key={value.id} value={value.id}>
              {value.name}
            </option>
          ))}
        </select>
      </label>
      <p className={styles.help}>
        {catalog.ycb_objects.length} scanned objects with native collision
        geometry. Reset & preview loads the chosen object; the actual object ID
        and instruction are recorded.
      </p>
    </>
  );
}

function formatElapsed(seconds: number) {
  const value = Math.floor(seconds);
  return value >= 60
    ? `${Math.floor(value / 60)}m ${String(value % 60).padStart(2, "0")}s`
    : `${value}s`;
}
function progressText(
  progress?: {
    phase?: string;
    bytes_on_disk?: number;
    approximate_bytes?: number | null;
    step?: number;
    max_steps?: number;
  } | null,
) {
  if (progress?.phase === "preparing_model") {
    const gb = (value: number) => (value / 1_000_000_000).toFixed(2);
    return `Preparing model · checkpoint ${gb(progress.bytes_on_disk ?? 0)}${progress.approximate_bytes ? ` / ~${gb(progress.approximate_bytes)}` : ""} GB on disk`;
  }
  if (progress?.phase === "model_ready") return "Checkpoint ready";
  if (progress?.phase === "loading_policy") return "Loading policy";
  if (progress?.phase === "running" || progress?.phase === "complete")
    return `Step ${progress.step ?? 0}/${progress.max_steps ?? 0}`;
  return "";
}
