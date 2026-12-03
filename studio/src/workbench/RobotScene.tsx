"use client";

import RunEvidence from "./RunEvidence";

import { useEffect, useRef, useState } from "react";
import { Bot, Camera, RotateCcw, Cpu, Box } from "lucide-react";
import { api } from "./client";
import { taskGoal } from "./goals";
import { controlSummary, modelControlKind } from "./controls";
import type { Catalog, Graph, Job, SceneUpdate, Recording } from "./types";
import styles from "./scene.module.css";

const ACTIVE = ["running", "queued"];
const cameraName = (value: string) =>
  value === "agentview" || value === "base_camera"
    ? "Scene camera"
    : value.includes("eye_in_hand")
      ? "Wrist camera"
      : value.replaceAll("_", " ");

export default function RobotScene({
  guided = false,
  catalog,
  graph,
  job,
  onPreview,
  onSelectControl,
  onChooseTemplate,
}: {
  guided?: boolean;
  catalog: Catalog;
  graph: Graph;
  job: Job | null;
  onPreview: (job: Job) => void;
  onSelectControl: (kind: "motion" | "openvla" | "configure") => void;
  onChooseTemplate: () => void;
}) {
  const task = graph.nodes.find((node) => node.type === "task");
  const recordedVla = graph.nodes.some(
    (n) => n.type === "sample" && n.parameters.sample === "openvla",
  );
  const explicitConfig = task?.parameters.config as
    Record<string, unknown> | undefined;
  const matchingPreset = explicitConfig
    ? catalog.presets.find(
        (value) =>
          value.config.backend === explicitConfig.backend &&
          value.config.task === explicitConfig.task &&
          JSON.stringify(value.config.robots) ===
            JSON.stringify(explicitConfig.robots),
      )
    : undefined;
  const presetId = String(
    task?.parameters.preset ??
      matchingPreset?.id ??
      (recordedVla
        ? "openvla-libero"
        : task?.parameters.config
          ? ""
          : "ur5e-lift"),
  );
  const preset = catalog.presets.find((value) => value.id === presetId);
  const baseConfig = (task?.parameters.config ??
    preset?.config ??
    {}) as Record<string, unknown>;
  const config = { ...baseConfig };
  if (Array.isArray(task?.parameters.asset_ids)) {
    const kwargs = {
      ...((baseConfig.kwargs ?? {}) as Record<string, unknown>),
    };
    delete kwargs.asset_ids;
    if (task.parameters.asset_ids.length)
      kwargs.asset_ids = task.parameters.asset_ids;
    config.kwargs = kwargs;
  }
  const connected = taskGoal(graph, task?.id).policy;
  const modelId = graph.edges.find(
    (edge) => edge.target === connected?.id && edge.target_port === "model",
  )?.source;
  const modelNode = graph.nodes.find(
    (node) => node.id === modelId && node.type === "model",
  );
  const policy = connected?.type === "policy" ? connected : undefined;
  const control = controlSummary(
    connected?.type === "adapter"
      ? modelControlKind(
          catalog.models.find(
            (item) => item.id === modelNode?.parameters.recipe,
          )?.runtime,
        )
      : (policy?.parameters.kind as string | undefined),
  );
  const canUseOpenVla =
    config.backend === "libero" &&
    String(config.task).startsWith("libero_spatial/");
  const model = catalog.models.find(
    (item) =>
      item.id === (modelNode?.parameters.recipe ?? "openvla-libero-spatial"),
  );
  if (
    connected?.type === "adapter" &&
    model &&
    model.language_conditioned !== false
  )
    control.title = `${model.family} · language-conditioned policy`;
  const [frame, setFrame] = useState<
    (SceneUpdate & { sourceId: string; recordingPath?: string }) | null
  >(null);
  const [camera, setCamera] = useState("");
  const [error, setError] = useState("");
  const [pending, setPending] = useState(false);
  const [recordingData, setRecordingData] = useState<{
    sourceId: string;
    items: Recording[];
  } | null>(null);
  const [recordingPath, setRecordingPath] = useState("");
  const [playIndex, setPlayIndex] = useState(0);
  const [playing, setPlaying] = useState(false);
  const playingFetch = useRef<number | null>(null);
  const pendingSeek = useRef<{ epoch: number; index: number } | null>(null);
  const selectionEpoch = useRef({ key: "", epoch: 0 });
  const [seeking, setSeeking] = useState(false);
  const [slowSeek, setSlowSeek] = useState(false);
  const [imageUnavailable, setImageUnavailable] = useState(false);
  const source = job;
  const recordings =
    recordingData?.sourceId === source?.id ? (recordingData?.items ?? []) : [];

  useEffect(() => {
    if (!seeking) {
      setSlowSeek(false);
      return;
    }
    const timer = setTimeout(() => setSlowSeek(true), 350);
    return () => clearTimeout(timer);
  }, [seeking]);

  useEffect(() => {
    setFrame(null);
    setCamera("");
    setError("");
    setImageUnavailable(false);
  }, [presetId, task?.parameters.config, source?.id]);
  useEffect(() => {
    if (!source) return;
    let live = true;
    let timer: ReturnType<typeof setInterval> | undefined;
    let fetching = false;
    const refresh = async () => {
      if (fetching) return;
      fetching = true;
      try {
        const value = await api<SceneUpdate>(`/jobs/${source.id}/scene`);
        if (!live) return;
        if (value.available) setFrame({ ...value, sourceId: source.id });
        if (!ACTIVE.includes(value.job_status)) {
          if (timer) clearInterval(timer);
        }
      } catch (e) {
        if (live) setError((e as Error).message);
      } finally {
        fetching = false;
      }
    };
    void refresh();
    timer = setInterval(refresh, 500);
    return () => {
      live = false;
      if (timer) clearInterval(timer);
    };
  }, [source?.id, source?.status]);

  useEffect(() => {
    setPlaying(false);
    setPlayIndex(0);
    setRecordingPath("");
    setRecordingData(null);
    setSeeking(false);
    let live = true;
    if (source && !ACTIVE.includes(source.status)) {
      api<Recording[]>(`/jobs/${source.id}/recordings`)
        .then((items) => {
          if (live) setRecordingData({ sourceId: source.id, items });
        })
        .catch(() => {});
    }
    return () => {
      live = false;
    };
  }, [source?.id, source?.status]);
  const observation =
    frame?.sourceId === source?.id ? frame?.observation : undefined;
  const selectedRecording =
    recordings.find((r) => r.path === recordingPath) ??
    recordings.find(
      (r) => r.seed === observation?.seed && r.task === observation?.task,
    ) ??
    recordings[0];
  const selectionKey = `${source?.id ?? ""}|${selectedRecording?.path ?? ""}`;
  if (selectionEpoch.current.key !== selectionKey)
    selectionEpoch.current = {
      key: selectionKey,
      epoch: selectionEpoch.current.epoch + 1,
    };
  const seek = async (index: number): Promise<boolean> => {
    if (
      !source ||
      !selectedRecording ||
      selectionEpoch.current.key !== `${source.id}|${selectedRecording.path}`
    )
      return false;
    const epoch = selectionEpoch.current.epoch;
    if (playingFetch.current === epoch) {
      pendingSeek.current = { epoch, index };
      return false;
    }
    playingFetch.current = epoch;
    setSeeking(true);
    try {
      const packet = await api<SceneUpdate>(
        `/jobs/${source.id}/frame?path=${encodeURIComponent(selectedRecording.path)}&index=${index}`,
      );
      if (selectionEpoch.current.epoch !== epoch) return false;
      setFrame({
        ...packet,
        sourceId: source.id,
        recordingPath: selectedRecording.path,
      });
      setPlayIndex(index);
      return true;
    } catch (e) {
      if (selectionEpoch.current.epoch === epoch) {
        setError((e as Error).message);
        setPlaying(false);
      }
      return false;
    } finally {
      if (playingFetch.current === epoch) playingFetch.current = null;
      if (selectionEpoch.current.epoch === epoch) {
        setSeeking(false);
        const queued = pendingSeek.current;
        pendingSeek.current = null;
        if (queued?.epoch === epoch && queued.index !== index)
          void seek(queued.index);
      }
    }
  };
  useEffect(() => {
    if (recordingPath && selectedRecording?.path === recordingPath) {
      setFrame(null);
      void seek(0);
    }
  }, [recordingPath]);
  const matches =
    observation &&
    (!task ||
      (observation.task === config.task &&
        observation.backend === config.backend &&
        (observation.environment_config
          ? sceneIdentity(observation.environment_config) ===
            sceneIdentity(config)
          : !Array.isArray(task.parameters.asset_ids))));
  const current =
    matches && (!recordingPath || frame?.recordingPath === recordingPath)
      ? observation
      : undefined;
  const displayedIndex =
    selectedRecording &&
    current?.seed === selectedRecording.seed &&
    current.task === selectedRecording.task
      ? Math.min(current.step, selectedRecording.steps)
      : playIndex;
  useEffect(() => {
    if (!playing || !selectedRecording) return;
    const timer = setInterval(() => {
      if (displayedIndex >= selectedRecording.steps) {
        setPlaying(false);
        return;
      }
      void seek(displayedIndex + 1);
    }, 1000 / selectedRecording.hz);
    return () => clearInterval(timer);
  }, [playing, displayedIndex, selectedRecording?.path, source?.id]);
  const cameras = current ? Object.keys(current.images) : [];
  const selectedCamera = cameras.includes(camera)
    ? camera
    : (cameras[0] ?? "agentview");
  const image =
    current?.images[selectedCamera] ??
    (!!presetId &&
    !Array.isArray(task?.parameters.asset_ids) &&
    !imageUnavailable
      ? `/api/workbench/previews/${presetId}`
      : undefined);
  const active = pending || !!(job && ACTIVE.includes(job.status));
  const nativeLive =
    current?.phase === "running" && frame?.job_status === "running";
  const phase = !current
    ? image
      ? "Recorded scene preview"
      : "Ready to create environment"
    : frame?.job_status === "failed"
      ? "Last observation · run failed"
      : current.phase === "running" && !nativeLive
        ? "Last simulation observation"
        : ((
            {
              running: "Live simulation",
              ready: "Fresh reset observation",
              playback: "Recorded playback",
              loading_policy: "Loading local policy",
              complete: "Rollout finished",
              recorded: "Recorded episode",
              error: "Simulation error",
            } as Record<string, string>
          )[current.phase] ?? current.phase);
  const robots =
    current?.robots ?? (config.robots as string[] | undefined) ?? [];
  const instruction = current?.instruction ?? String(config.instruction ?? "");
  const configuredGoal = task
    ? taskGoal(graph, task.id).text
    : String(
        graph.nodes.find((node) => node.type === "goal")?.parameters.text ?? "",
      ).trim();
  const actualGoal = String(
    current?.policy?.effective_instruction ??
      current?.policy?.instruction_override ??
      "",
  ).trim();
  const policyGoal = configuredGoal || instruction;
  const recordedGoal = actualGoal || instruction;
  const showPreviousGoal =
    !!current &&
    ["running", "complete", "playback", "recorded"].includes(current.phase) &&
    recordedGoal !== policyGoal;
  const knownGoalOutcome =
    current?.evaluation_scope?.instruction_matches_native_task ??
    recordedGoal === instruction;
  const baselineRun = current?.evaluation_scope
    ? current.evaluation_scope.purpose === "baseline"
    : current?.policy?.uses_instruction === false ||
      (current?.phase === "ready" && control.baseline);
  const languageInput = current?.policy?.language_input as
    { instruction?: string; token_count?: number } | undefined;

  const modelLabel = modelNode
    ? modelNode.parameters.local_path
      ? "Your local model checkpoint"
      : modelNode.parameters.repository
        ? String(modelNode.parameters.repository)
        : (model?.name ?? "VLA checkpoint")
    : policy?.parameters.kind === "process"
      ? "Your local model process"
      : policy?.parameters.kind === "lerobot"
        ? "Your LeRobot checkpoint"
        : policy?.parameters.kind === "python"
          ? "Your Python policy"
          : policy?.parameters.kind === "random"
            ? "Random actions · baseline"
            : policy?.parameters.kind === "motion"
              ? "Motion check · scripted movement"
              : policy
                ? "Zero actions · baseline"
                : recordedVla
                  ? "OpenVLA 7B · recorded example"
                  : "Recorded sample";
  const runningMessage = source
    ? Object.values(source.nodes).find((value) => value.status === "running")
        ?.message
    : undefined;
  const reset = async () => {
    setError("");
    setPending(true);
    try {
      const result = await api<Job>(
        "/preview",
        task?.parameters ?? { preset: presetId },
      );
      onPreview(result);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setPending(false);
    }
  };

  if (!task && !graph.nodes.some((node) => node.type === "sample")) {
    return (
      <section className={styles.scene} aria-label="Robot and environment">
        <div className={styles.heading}>
          <strong>Robot & environment</strong>
        </div>
        <div className={styles.body}>
          <p>No robot environment is connected.</p>
          <p>
            A planner can run on its own. Add a Robot & environment node to
            simulate a policy.
          </p>
        </div>
      </section>
    );
  }

  return (
    <section className={styles.scene} aria-label="Robot and environment">
      <div className={styles.heading}>
        <div>
          <Bot size={17} />
          <strong>Robot & environment</strong>
          <span className={nativeLive ? styles.live : styles.phase}>
            {phase}
          </span>
        </div>
        {!guided && (
          <button disabled={active} onClick={reset}>
            <RotateCcw size={13} />
            Reset & preview
          </button>
        )}
      </div>
      <div className={styles.body}>
        {!guided &&
          (task || graph.nodes.some((node) => node.type === "sample")) && (
            <button disabled={active} onClick={onChooseTemplate}>
              Choose compatible template
            </button>
          )}
        {!guided && (policy || modelNode) && (
          <div
            className={styles.controlStatus}
            aria-label="Selected robot control"
          >
            <small>SELECTED CONTROL</small>
            <strong>{control.title}</strong>
            <p>{control.detail}</p>
            {Boolean(connected?.parameters.experimental_transfer) && (
              <p>
                Experimental transfer from LIBERO. Native controller/observation
                conversion is declared; task performance is unverified.
              </p>
            )}
            {control.baseline && (
              <div>
                {policy?.parameters.kind !== "motion" && (
                  <button
                    disabled={active}
                    onClick={() => onSelectControl("motion")}
                  >
                    Try motion check
                  </button>
                )}
                {canUseOpenVla && (
                  <button
                    disabled={active}
                    onClick={() => onSelectControl("openvla")}
                  >
                    Use pretrained OpenVLA
                  </button>
                )}
                <button
                  disabled={active}
                  onClick={() => onSelectControl("configure")}
                >
                  Choose policy
                </button>
              </div>
            )}
          </div>
        )}
        <div className={styles.camera}>
          {image ? (
            <img
              src={image}
              data-testid="robot-camera-frame"
              data-step={current?.step ?? 0}
              alt={`${robots.join(" + ") || "Robot"} in its native ${String(config.task ?? "simulation")} environment`}
              onError={() => setImageUnavailable(true)}
            />
          ) : (
            <div className={styles.placeholder}>
              <Box size={34} />
              <strong>{robots.join(" + ") || "Robot environment"}</strong>
              <span>Create the environment to see its native cameras.</span>
            </div>
          )}
          <div className={styles.cameraLabel}>
            <Camera size={12} />
            {cameraName(selectedCamera)}
            {current && (
              <span>
                {current.simulation_time.toFixed(2)} s · step {current.step}/
                {current.max_steps}
              </span>
            )}
          </div>
          {cameras.length > 1 && (
            <select
              aria-label="Robot camera"
              value={selectedCamera}
              onChange={(e) => setCamera(e.target.value)}
            >
              {cameras.map((name) => (
                <option key={name} value={name}>
                  {cameraName(name)}
                </option>
              ))}
            </select>
          )}
        </div>
        {current && (
          <div className={styles.frameStatus} aria-live="off">
            {nativeLive
              ? `Live simulation · step ${current.step}/${current.max_steps}`
              : current.phase === "loading_policy"
                ? "Loading policy — robot has not started stepping"
                : current.phase === "ready"
                  ? "Environment preview — waiting for a policy run"
                  : current.phase === "playback" || current.phase === "recorded"
                    ? `Recorded frame · step ${current.step}`
                    : `Last simulation frame · step ${current.step}`}
          </div>
        )}
        {current?.diagnostics?.physics && (
          <details open className={styles.frameStatus}>
            <summary>Physical feedback</summary>
            <p>
              {current.diagnostics.physics.active_grasps} grasps ·{" "}
              {current.diagnostics.physics.stable_grasps} stable ·{" "}
              {current.diagnostics.physics.objects_placed} objects in native
              target bins
            </p>
            <p>
              Gripper contact force:{" "}
              {current.diagnostics.physics.max_gripper_force_N.toFixed(2)} N ·
              grasp losses: {current.diagnostics.physics.events.grasp_losses}
            </p>
            <small>
              Privileged simulator estimates sampled at control boundaries.
            </small>
          </details>
        )}
        {!!selectedRecording && (
          <div className={styles.replay} aria-label="Robot recording playback">
            <button
              onClick={async () => {
                if (playing) {
                  setPlaying(false);
                  return;
                }
                const epoch = selectionEpoch.current.epoch;
                if (
                  displayedIndex >= selectedRecording.steps &&
                  !(await seek(0))
                )
                  return;
                if (selectionEpoch.current.epoch === epoch) setPlaying(true);
              }}
            >
              {playing ? "Pause recording" : "Play recording"}
            </button>
            <input
              aria-label="Robot recording frame"
              type="range"
              min={0}
              max={selectedRecording.steps}
              value={displayedIndex}
              onChange={(e) => {
                setPlaying(false);
                void seek(Number(e.target.value));
              }}
            />
            <span className={styles.replayPosition} aria-busy={seeking}>
              <span data-testid="recording-frame-position" aria-live="off">
                {displayedIndex}/{selectedRecording.steps}
              </span>
              <small role="status">
                {slowSeek ? (playing ? "Buffering…" : "Loading frame…") : ""}
              </small>
            </span>
            {recordings.length > 1 && (
              <select
                aria-label="Recorded episode"
                value={selectedRecording.path}
                onChange={(e) => {
                  setPlaying(false);
                  setPlayIndex(0);
                  setRecordingPath(e.target.value);
                }}
              >
                {recordings.map((r) => (
                  <option key={r.path} value={r.path}>
                    {r.task} · seed {r.seed}
                  </option>
                ))}
              </select>
            )}
          </div>
        )}
        {source && (
          <RunEvidence
            job={source.id}
            status={source.status}
            path={selectedRecording?.path}
            onSeek={(frame) => {
              setPlaying(false);
              void seek(frame);
            }}
          />
        )}
        {current?.control_contract && (
          <details className={styles.contract}>
            <summary>
              Environment contract ·{" "}
              {current.control_contract.action_names.length} controls
            </summary>
            <p>
              {String(
                current.control_contract.action_semantics.representation ??
                  "Native controller",
              )}{" "}
              · {current.control_contract.control_hz} Hz
            </p>
            <p>
              {current.control_contract.state_names.length} state fields ·
              cameras:{" "}
              {Object.keys(current.control_contract.camera_shapes).join(", ") ||
                "none"}
            </p>
            <pre
              tabIndex={0}
              role="region"
              aria-label="Environment contract JSON"
            >
              {JSON.stringify(current.control_contract, null, 2)}
            </pre>
            <button
              onClick={() => {
                const url = URL.createObjectURL(
                  new Blob(
                    [JSON.stringify(current.control_contract, null, 2)],
                    { type: "application/json" },
                  ),
                );
                const link = document.createElement("a");
                link.href = url;
                link.download = "environment-contract.json";
                document.body.appendChild(link);
                link.click();
                link.remove();
                setTimeout(() => URL.revokeObjectURL(url), 1000);
              }}
            >
              Save environment contract
            </button>
          </details>
        )}
        <div className={styles.details}>
          {!guided && (
            <div className={styles.environmentName}>
              <small>ENVIRONMENT</small>
              <strong>
                {task?.parameters.config
                  ? String(config.task ?? "Custom environment")
                  : (preset?.name ?? "Robot environment")}
              </strong>
              <span>
                {robots.join(" + ")} · {String(config.backend ?? "simulation")}
              </span>
            </div>
          )}
          <div className={styles.goal}>
            <small>YOUR GOAL</small>
            <p>{policyGoal}</p>
            {showPreviousGoal && (
              <>
                <p className={styles.override}>
                  {graph.nodes.some((node) => node.type === "rollout")
                    ? "Goal edited. Run workflow to apply it."
                    : "Goal edited. Choose a live workflow to try it."}
                </p>
                <small>
                  {current?.phase === "running"
                    ? "CURRENT RUN GOAL"
                    : "LAST RUN GOAL"}
                </small>
                <p>{recordedGoal}</p>
              </>
            )}
          </div>
          {typeof current?.policy?.active_instruction === "string" && (
            <div className={styles.goal}>
              <small>PLAN STEP {String(current.policy.plan_step ?? "")}</small>
              <p>{String(current.policy.active_instruction)}</p>
              <span>
                Instruction transition follows the configured step budget.
              </span>
            </div>
          )}
          {typeof languageInput?.instruction === "string" && (
            <div className={styles.goal} aria-label="Verified model input">
              <small>MODEL INPUT</small>
              <p>{languageInput.instruction}</p>
              <span>
                Tokenized for inference · {languageInput.token_count} tokens.
                Instruction delivery does not establish task completion.
              </span>
            </div>
          )}
          {current &&
            ["running", "complete", "playback", "recorded"].includes(
              current.phase,
            ) && (
              <div className={styles.goal} aria-label="Evaluation scope">
                <small>{baselineRun ? "BASELINE CHECK" : "RESULT SCOPE"}</small>
                <p>
                  {current.evaluation_scope?.purpose === "numeric_goal"
                    ? "This policy follows the native numeric target; editing a language instruction does not move that target."
                    : current.evaluation_scope?.purpose === "state_policy"
                      ? current.evaluation_scope.label
                      : baselineRun
                        ? "This controller checks movement or data collection; it does not follow language goals."
                        : knownGoalOutcome
                          ? "The native task criterion matches this run's instruction."
                          : "Goal outcome is unverified. Review the recording to judge whether the robot followed your instruction."}
                </p>
                {typeof current.success === "boolean" && knownGoalOutcome && (
                  <p>
                    Native task criterion:{" "}
                    {current.success ? "reached" : "not reached at this frame"}.
                  </p>
                )}
                {typeof current.success === "boolean" && !knownGoalOutcome && (
                  <details>
                    <summary>Original benchmark task feedback</summary>
                    <p>{instruction}</p>
                    <p>
                      Native criterion:{" "}
                      {current.success
                        ? "reached"
                        : "not reached at this frame"}
                      . This evaluates the original task, not your custom
                      instruction.
                    </p>
                    {current.task_metadata?.terminate_on_native_success ===
                      false && (
                      <p>This criterion does not stop your custom-goal run.</p>
                    )}
                  </details>
                )}
              </div>
            )}
          {current?.success === true &&
            !baselineRun &&
            knownGoalOutcome &&
            !showPreviousGoal && (
              <div className={styles.goalReached}>
                {["numeric_goal", "state_policy"].includes(
                  current.evaluation_scope?.purpose ?? "",
                )
                  ? "Native target reached"
                  : current.phase === "playback" || current.phase === "recorded"
                    ? "Recorded goal reached"
                    : "Goal reached"}
              </div>
            )}
          <div className={styles.model}>
            <Cpu size={15} />
            <div>
              <strong>{modelLabel}</strong>
              <span>
                {modelNode
                  ? `${String(modelNode.parameters.device ?? "cuda").toUpperCase()} · local inference · ${model?.approximate_download_gb ?? "~15"} GB first download`
                  : "Runs on this machine"}
              </span>
            </div>
          </div>
          {!guided && current?.action && (
            <div className={styles.action}>
              <small>NATIVE ROBOT ACTION</small>
              <code>{current.action.map((v) => v.toFixed(3)).join("  ")}</code>
              {nativeLive && (current.small_motion_steps ?? 0) >= 20 && (
                <p className={styles.override}>
                  Small motion commands for {current.small_motion_steps} steps.
                  The policy may be pausing.
                </p>
              )}
            </div>
          )}
          <p className={styles.status}>
            {error ||
              runningMessage ||
              (guided
                ? "Watch the live camera during a run. Saved recordings can be replayed and inspected here."
                : current
                  ? "Camera and state come from the native simulation. Recorded episodes remain available below."
                  : image
                    ? "This is an actual recorded scene preview. Reset creates a fresh environment; Run workflow lets the policy control it."
                    : "Reset & preview loads this robot and object configuration. Run workflow lets a compatible policy control it.")}
          </p>
        </div>
      </div>
    </section>
  );
}

function sceneIdentity(config: Record<string, unknown>) {
  const stable = (value: unknown): unknown =>
    Array.isArray(value)
      ? value.map(stable)
      : value && typeof value === "object"
        ? Object.fromEntries(
            Object.entries(value)
              .sort(([a], [b]) => a.localeCompare(b))
              .map(([key, item]) => [key, stable(item)]),
          )
        : value;
  return JSON.stringify(
    stable({
      backend: config.backend,
      task: config.task,
      robots: config.robots ?? [],
      cameras: config.cameras ?? [],
      camera_size: config.camera_size ?? [128, 128],
      control_hz: config.control_hz ?? 20,
      kwargs: config.kwargs ?? {},
    }),
  );
}
