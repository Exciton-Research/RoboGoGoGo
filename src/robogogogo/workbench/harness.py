"""AllenAI VLA Evaluation Harness bridge using its native benchmark and model APIs."""

import hashlib
import json
import uuid
from pathlib import Path

import numpy as np
from vla_eval.benchmarks.base import StepBenchmark
from vla_eval.benchmarks.base import StepResult as HarnessStepResult
from vla_eval.model_servers import PredictModelServer
from vla_eval.specs import DimSpec

from .backends import make_environment
from .contracts import EnvironmentSpec, Observation, TaskConfig
from .episodes import EpisodeWriter
from .policies import ProcessPolicy, make_policy


def _signature(spec, kind):
    values = (
        dict(
            names=spec.action_names,
            low=spec.action_low,
            high=spec.action_high,
            semantics=spec.action_semantics,
        )
        if kind == "action"
        else dict(names=spec.state_names)
    )
    values.update(
        backend=spec.config.backend,
        backend_version=spec.backend_version,
        robots=spec.config.robots,
        control_hz=spec.config.control_hz,
    )
    if kind == "state":
        values["cameras"] = spec.camera_shapes
    digest = hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:16]
    return f"robogogogo.native.{kind}.{digest}"


def _action_spec(spec):
    return {
        "native": DimSpec(
            "native",
            len(spec.action_names),
            _signature(spec, "action"),
            description=json.dumps(spec.action_semantics, sort_keys=True),
        )
    }


def _observation_spec(spec):
    return {"state": DimSpec("state", len(spec.state_names), _signature(spec, "state"))}


class WorkbenchBenchmark(StepBenchmark):
    """One TaskConfig per harness benchmark entry; seeds become named tasks.

    Sync mode is supported. Live mode requires an embodiment-specific hold action,
    which this generic adapter deliberately leaves to specialized subclasses.
    """

    def __init__(self, config, seeds=(0,), recordings_dir=None):
        super().__init__()
        if isinstance(config, (str, Path)):
            config = json.loads(Path(config).read_text())
        self.config = TaskConfig.from_dict(config)
        if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds):
            raise ValueError("Harness seeds must be nonnegative integers")
        if len(seeds) != len(set(seeds)):
            raise ValueError("Harness seeds must be distinct")
        self.seeds = tuple(seeds)
        self.recordings_dir = Path(recordings_dir) if recordings_dir else None
        self.env, self.writer, self.spec = None, None, None
        self.step_dt = 1 / self.config.control_hz
        self._last_obs = None

    @classmethod
    def configure_render(cls, mode):
        if mode != "gpu":
            return super().configure_render(mode)
        import os

        os.environ.setdefault("MUJOCO_GL", "egl")
        return {"MUJOCO_GL": os.environ["MUJOCO_GL"]}

    def _ensure_spec(self):
        if self.spec is None:
            env = make_environment(self.config)
            try:
                env.reset(self.seeds[0])
                self.spec = env.spec
            finally:
                env.close()
        return self.spec

    def get_tasks(self):
        return [dict(name=f"{self.config.task}/seed-{seed}", seed=seed) for seed in self.seeds]

    def get_action_spec(self):
        return _action_spec(self._ensure_spec())

    def get_observation_spec(self):
        return _observation_spec(self._ensure_spec())

    def get_metadata(self):
        return dict(
            max_steps=self.config.max_steps,
            control_hz=self.config.control_hz,
            workbench_environment=self._ensure_spec().to_dict(),
            mode="sync",
        )

    def reset(self, task):
        self._finish_recording("interrupted")
        if self.env is not None:
            self.env.close()
        # Harness injects episode_idx for repeated trials. Disjoint seed lanes avoid
        # accidentally repeating seed 1 in seed-0/trial-1 and seed-1/trial-0.
        episode_idx = task.get("episode_idx", 0)
        if type(episode_idx) is not int or episode_idx < 0:
            raise ValueError("Harness episode_idx must be a nonnegative integer")
        stride = max(self.seeds) - min(self.seeds) + 1
        self.seed = task["seed"] + episode_idx * stride
        self.env = make_environment(self.config)
        self._last_obs = self.env.reset(self.seed)
        actual = self.env.spec
        if self.spec is not None and (
            _signature(actual, "action") != _signature(self.spec, "action")
            or _signature(actual, "state") != _signature(self.spec, "state")
        ):
            raise ValueError("Environment contract changed between harness episodes")
        self.spec = actual
        # Plain JSON string survives the harness's wire task field allowlist.
        task["workbench_environment_json"] = json.dumps(actual.to_dict())
        task["workbench_seed"] = self.seed
        if self.recordings_dir is not None:
            self.writer = EpisodeWriter(
                self.recordings_dir,
                actual,
                self._last_obs,
                seed=self.seed,
                policy={"kind": "vla-eval-model-server"},
            )
        return self._last_obs

    def step(self, action):
        value = self.spec.validate_action(action["actions"])
        result = self.env.step(value)
        self._last_obs = result.observation
        if self.writer is not None:
            self.writer.append(value, result)
        done = result.terminated or result.truncated
        if done:
            self._finish_recording("terminated" if result.terminated else "truncated")
        return HarnessStepResult(
            result.observation, result.reward, done, {"success": result.success, "seed": self.seed}
        )

    def make_obs(self, raw_obs, task):
        return dict(
            images=raw_obs.images,
            state=raw_obs.state,
            timestamp=raw_obs.timestamp,
            task_description=self.spec.config.instruction,
        )

    def get_step_result(self, step_result):
        if step_result.info.get("success") is None:
            raise ValueError("Native backend does not provide a known task-success label")
        self._finish_recording("harness_step_limit" if not step_result.done else "complete")
        return dict(success=step_result.info["success"], seed=self.seed)

    async def get_time(self):
        return self._last_obs.timestamp if self._last_obs is not None else 0.0

    def render(self):
        return next(iter(self._last_obs.images.values()), None) if self._last_obs else None

    def _finish_recording(self, reason):
        if self.writer is not None:
            try:
                if self.writer.results:
                    self.writer.save(
                        self.recordings_dir / f"episode-{uuid.uuid4().hex}.zip", end_reason=reason
                    )
            finally:
                self.writer.close()
                self.writer = None

    def cleanup(self):
        try:
            self._finish_recording("interrupted")
        finally:
            if self.env is not None:
                self.env.close()
                self.env = None


class WorkbenchPolicyServer(PredictModelServer):
    """Expose a native workbench policy through the upstream WebSocket protocol."""

    def __init__(self, spec, policy="zero", policy_command=None, policy_timeout=60):
        super().__init__(max_rows=1)
        self.spec = spec if isinstance(spec, EnvironmentSpec) else EnvironmentSpec.from_dict(spec)
        self.policy, self.command, self.timeout = policy, policy_command, policy_timeout
        self.controllers = {}

    def get_action_spec(self):
        return _action_spec(self.spec)

    def get_observation_spec(self):
        return _observation_spec(self.spec)

    def reset_episodes(self, rows):
        for row in rows:
            task = row.episode.config["task"]
            actual = EnvironmentSpec.from_dict(json.loads(task["workbench_environment_json"]))
            if _signature(actual, "action") != _signature(self.spec, "action"):
                raise ValueError("Harness model received an incompatible native action contract")
            if _signature(actual, "state") != _signature(self.spec, "state"):
                raise ValueError("Harness model received incompatible proprioception")
            previous = self.controllers.pop(row.id, None)
            if previous is not None and hasattr(previous, "close"):
                previous.close()
            seed = task["workbench_seed"]
            self.controllers[row.id] = (
                ProcessPolicy(self.command, actual, seed=seed, timeout=self.timeout)
                if self.command
                else make_policy(self.policy, actual, seed=seed)
            )

    def predict(self, obs, row):
        observation = Observation(
            np.asarray(obs["state"]), obs.get("images", {}), float(obs.get("timestamp", 0))
        )
        observation.validate(self.spec)
        action = self.controllers[row.id].act(observation, instruction=obs["task_description"])
        return {"actions": self.spec.validate_action(action)}

    def finish_episodes(self, rows, results):
        for row in rows:
            controller = self.controllers.pop(row.id, None)
            if controller is not None and hasattr(controller, "close"):
                controller.close()
