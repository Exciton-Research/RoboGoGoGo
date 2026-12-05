"""ManiSkill single-environment adapter with explicit robot and controller selection."""

import copy
import os
from dataclasses import replace
from importlib import metadata
from pathlib import Path

import numpy as np

from .contracts import EnvironmentSpec, Observation, StepResult


def prepare_maniskill():
    os.environ.setdefault("MS_ASSET_DIR", str(Path("runs/workbench/maniskill-assets").resolve()))
    import mani_skill.envs  # noqa: F401


def catalog():
    prepare_maniskill()
    from mani_skill.agents.registration import REGISTERED_AGENTS
    from mani_skill.utils.registration import REGISTERED_ENVS

    return dict(
        version=metadata.version("mani-skill"),
        robots=sorted(REGISTERED_AGENTS),
        tasks=[
            dict(task=k, robots=getattr(v.cls, "SUPPORTED_ROBOTS", []))
            for k, v in sorted(REGISTERED_ENVS.items())
        ],
    )


def _numpy(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def _flatten(tree, prefix="agent"):
    if isinstance(tree, dict):
        return [
            (name, value)
            for key in sorted(tree)
            for name, value in _flatten(tree[key], f"{prefix}.{key}")
        ]
    return [(prefix, _numpy(tree).reshape(-1))]


def selected_ycb_task(asset_ids):
    """Restrict upstream YCB sampling before native geometry is constructed."""
    if (
        not isinstance(asset_ids, list)
        or not asset_ids
        or len(asset_ids) > 100
        or any(not isinstance(value, str) for value in asset_ids)
        or len(set(asset_ids)) != len(asset_ids)
    ):
        raise ValueError("asset_ids must be a nonempty list of distinct YCB model IDs")
    from mani_skill.envs.tasks.tabletop.pick_single_ycb import PickSingleYCBEnv
    from mani_skill.utils.registration import REGISTERED_ENVS, register_env

    uid = "RoboGoGoGoPickYCB-v0"
    if uid not in REGISTERED_ENVS:

        @register_env(uid, max_episode_steps=400, asset_download_ids=["ycb"])
        class SelectedYCB(PickSingleYCBEnv):
            def __init__(self, *args, selected_asset_ids, **kwargs):
                self.selected_asset_ids = selected_asset_ids
                super().__init__(*args, **kwargs)

            def _load_scene(self, options):
                if not set(self.selected_asset_ids) <= set(self.all_model_ids):
                    raise ValueError("Unknown or unsupported YCB model ID in asset_ids")
                self.all_model_ids = np.asarray(self.selected_asset_ids)
                return super()._load_scene(options)

    return uid


class ManiSkillEnvironment:
    def __init__(self, config):
        if not config.robots:
            raise ValueError("ManiSkill requires explicit robot_uids in robots")
        reserved = {"num_envs", "robot_uids", "obs_mode", "max_episode_steps", "render_mode"}
        if reserved & config.kwargs.keys():
            raise ValueError("Use task fields instead of overriding ManiSkill contracts")
        self.config, self.env, self.steps = config, None, 0

    def reset(self, seed):
        if type(seed) is not int or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        prepare_maniskill()
        import gymnasium as gym
        import torch

        self.close()
        c = self.config
        kwargs = copy.deepcopy(c.kwargs)
        asset_ids = kwargs.pop("asset_ids", None)
        task = c.task
        if asset_ids is not None:
            if task != "PickSingleYCB-v1":
                raise ValueError("asset_ids is supported only for PickSingleYCB-v1")
            task = selected_ycb_task(asset_ids)
            kwargs["selected_asset_ids"] = asset_ids
        if "control_mode" not in kwargs:
            raise ValueError("ManiSkill requires an explicit kwargs.control_mode")
        sim = kwargs.setdefault("sim_config", {})
        if "control_freq" in sim and sim["control_freq"] != c.control_hz:
            raise ValueError("ManiSkill sim_config.control_freq disagrees with control_hz")
        sim["control_freq"] = c.control_hz
        sensors = kwargs.setdefault("sensor_configs", {})
        for key, value in (("height", c.camera_size[0]), ("width", c.camera_size[1])):
            if key in sensors and sensors[key] != value:
                raise ValueError("ManiSkill sensor size disagrees with camera_size")
            sensors[key] = value
        kwargs.setdefault("sim_backend", "physx_cpu")
        from mani_skill import format_path
        from mani_skill.agents.registration import REGISTERED_AGENTS

        for robot in c.robots:
            agent = REGISTERED_AGENTS[robot].agent_cls
            asset = getattr(agent, "urdf_path", None) or getattr(agent, "mjcf_path", None)
            if asset and not Path(format_path(str(asset))).exists():
                raise FileNotFoundError(
                    f"Missing assets for {robot}; run download-assets maniskill --asset {robot}"
                )
        robot_uids = c.robots[0] if len(c.robots) == 1 else tuple(c.robots)
        self.env = gym.make(
            task,
            num_envs=1,
            robot_uids=robot_uids,
            obs_mode="rgb" if c.cameras else "state_dict",
            max_episode_steps=c.max_steps,
            **kwargs,
        )
        self._native_reset_result = self.env.reset(seed=seed)
        self._reset_seed = seed
        raw, _ = self._native_reset_result
        native = self.env.unwrapped
        scene_assets = []
        if c.task == "PickSingleYCB-v1":
            scene_assets = [obj.name.rsplit("-", 1)[0] for obj in native._objs]
            label = ", ".join(value.split("_", 1)[-1].replace("_", " ") for value in scene_assets)
            c = replace(c, instruction=f"Pick up the {label} and move it to the green goal.")
            self.config = c
        if native.control_freq != c.control_hz:
            raise ValueError("ManiSkill native control rate differs from contract")
        space = native.single_action_space
        if not isinstance(space, gym.spaces.Box) or len(space.shape) != 1:
            raise ValueError("ManiSkill adapter requires a continuous vector action space")
        self.steps, self.ended = 0, False
        fields = _flatten(raw["agent"])
        controller = native.agent.controller
        components = getattr(controller, "controllers", {"native": controller})
        mapping = getattr(controller, "action_mapping", {"native": (0, space.shape[0])})
        self.spec = EnvironmentSpec(
            config=c,
            backend_version=metadata.version("mani-skill"),
            state_names=tuple(f"{key}.{i}" for key, val in fields for i in range(val.size)),
            action_names=tuple(f"control_{i}" for i in range(space.shape[0])),
            action_low=tuple(map(float, space.low)),
            action_high=tuple(map(float, space.high)),
            action_semantics={
                "representation": "ManiSkill native controller input",
                "control_mode": native.control_mode,
                "robots": list(c.robots),
                "action_mapping": mapping,
                "controllers": {k: repr(v.config) for k, v in components.items()},
            },
            camera_shapes={name: (*c.camera_size, 3) for name in c.cameras},
            runtime_versions={
                "sapien": metadata.version("sapien"),
                "torch": torch.__version__,
                "numpy": np.__version__,
            },
            task_metadata={
                "native_task": task,
                "privileged_state": False,
                "state_scope": "native agent proprioception only; task extras excluded",
                "asset_ids": scene_assets,
                "asset_subset": asset_ids,
                "asset_source": "YCB via ManiSkill" if scene_assets else "ManiSkill native task",
            },
        )
        return self._observation(raw)

    def _observation(self, raw):
        # Agent proprioception only; task extras include privileged object/goal state.
        obs = Observation(
            np.concatenate([value for _, value in _flatten(raw["agent"])]).astype(np.float32),
            {
                name: _numpy(raw["sensor_data"][name]["rgb"])[0].copy()
                for name in self.config.cameras
            },
            self.steps / self.config.control_hz,
        )
        obs.validate(self.spec)
        return obs

    def step(self, action):
        if self.env is None or self.ended:
            raise RuntimeError("Reset the environment before stepping")
        import torch

        action = self.spec.validate_action(action)
        native = torch.as_tensor(
            action[None], dtype=torch.float32, device=self.env.unwrapped.device
        )
        self._native_step_result = self.env.step(native)
        raw, reward, terminated, truncated, info = self._native_step_result
        self.steps += 1
        terminated, truncated = bool(_numpy(terminated).item()), bool(_numpy(truncated).item())
        truncated = truncated or self.steps >= self.config.max_steps
        success = bool(_numpy(info["success"]).item()) if "success" in info else None
        self.ended = terminated or truncated
        return StepResult(
            self._observation(raw),
            float(_numpy(reward).item()),
            terminated,
            truncated,
            success,
            diagnostics={"is_grasped": bool(_numpy(info["is_grasped"]).item())}
            if "is_grasped" in info
            else {},
        )

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


class ManiSkillTeacherView:
    """Run an upstream teacher through the portable recorder's single step path.

    Upstream solvers see their native Gym reset/step results and privileged scene.
    Learners still receive only the adapter's declared observation. Construct this
    after resetting the adapter; the solver's initial reset reuses that exact
    observation, avoiding a hidden second reset and broken frame/action alignment.
    The callback may raise to stop a bounded attempt after recording its last step.
    """

    def __init__(self, adapter, on_step):
        if adapter.env is None or adapter.steps != 0 or adapter.ended:
            raise ValueError("Create a teacher view immediately after a fresh reset")
        self.adapter, self.on_step, self.started = adapter, on_step, False

    @property
    def unwrapped(self):
        return self.adapter.env.unwrapped

    def reset(self, *, seed=None, options=None):
        if self.started or seed != self.adapter._reset_seed or options:
            raise ValueError("A teacher may reuse only its recorded initial reset and seed")
        self.started = True
        return self.adapter._native_reset_result

    def step(self, action):
        if not self.started:
            raise RuntimeError("The teacher must reset before stepping")
        action = self.adapter.spec.validate_action(action)
        result = self.adapter.step(action)
        self.on_step(action, result)
        return self.adapter._native_step_result
