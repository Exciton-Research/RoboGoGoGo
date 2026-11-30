"""Explicitly stepped MuJoCo tabletop physics adapted from the original Panda example.

Observations contain robot proprioception and cameras. Object poses and the
placement checker stay in info and never enter policy observations.
"""

import hashlib
import os
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .assets import REVISION, SOURCE, download, require_model
from .scene import HOME, TABLE_Z, TARGET, scene_xml

CAMERAS = ("overhead", "wrist")
ARM_NAMES = tuple(f"panda.joint{i}.position" for i in range(1, 8))
ACTION_NAMES = (*ARM_NAMES, "panda.gripper.opening")
PROPRIO_NAMES = (
    *ARM_NAMES,
    "panda.left_finger.position",
    "panda.right_finger.position",
    *(f"panda.joint{i}.velocity" for i in range(1, 8)),
    "panda.left_finger.velocity",
    "panda.right_finger.velocity",
    "eef.x",
    "eef.y",
    "eef.z",
    "eef.qx",
    "eef.qy",
    "eef.qz",
    "eef.qw",
)
ACTION_SEMANTICS = {
    "representation": "joint_position_targets",
    "units": [*(["rad"] * 7), "m"],
    "frame": "robot_joint_coordinates",
    "gripper": "total finger opening; 0 m closed, 0.08 m open",
    "reference_state": [[name] for name in ARM_NAMES]
    + [["panda.left_finger.position", "panda.right_finger.position"]],
}


class PandaTabletopEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        *,
        assets=None,
        download_assets=False,
        observation_mode="rgb",
        render_mode=None,
        max_steps=400,
        width=240,
        height=144,
    ):
        if observation_mode not in ("state", "rgb") or render_mode not in (None, "rgb_array"):
            raise ValueError("Use state/rgb observations and an optional rgb_array renderer")
        if (
            type(max_steps) is not int
            or max_steps < 1
            or any(type(v) is not int or not 32 <= v <= 1024 for v in (width, height))
        ):
            raise ValueError("Use a positive step budget and camera dimensions from 32 to 1024")
        cache = (
            Path(
                assets
                or os.environ.get(
                    "ROBOGOGOGO_PANDA_ASSETS", Path.cwd() / "runs/environments/panda/assets"
                )
            )
            .expanduser()
            .resolve()
        )
        try:
            path = require_model(cache)
        except (FileNotFoundError, ValueError):
            if not download_assets:
                raise
            path = download(cache)
        xml = scene_xml(path)
        canonical = xml.replace(str(path.parent / "assets"), "@panda/assets")
        self.model_hash = hashlib.sha256(canonical.encode()).hexdigest()
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.site = self.model.site("grasp_center").id
        self.block = self.model.body("block").id
        self.joint = self.model.joint("block_free")
        self.block_dof = int(self.joint.dofadr[0])
        self.fingers = {self.model.body(name).id for name in ("left_finger", "right_finger")}
        self.target = TARGET.copy()
        self.control_steps = 25
        self.dt = float(self.model.opt.timestep) * self.control_steps
        self.max_steps, self.observation_mode, self.render_mode = (
            max_steps,
            observation_mode,
            render_mode,
        )
        self.width, self.height, self.renderer = width, height, None
        self.action_space = spaces.Box(
            np.r_[self.model.jnt_range[:7, 0], 0.0],
            np.r_[self.model.jnt_range[:7, 1], 0.08],
            dtype=np.float64,
        )
        fields = {
            "proprio": spaces.Box(-np.inf, np.inf, (25,), np.float64),
            "previous_action": self.action_space,
            "time": spaces.Box(0.0, np.inf, (1,), np.float64),
        }
        if observation_mode == "rgb":
            fields.update(
                {name: spaces.Box(0, 255, (height, width, 3), np.uint8) for name in CAMERAS}
            )
        self.observation_space = spaces.Dict(fields)
        self.workbench_spec = {
            "action_names": list(ACTION_NAMES),
            "action_semantics": ACTION_SEMANTICS,
            "observation_names": {
                "proprio": list(PROPRIO_NAMES),
                "previous_action": [f"command.{name}" for name in ACTION_NAMES],
                "time": ["simulation.time"],
            },
            "task_metadata": {
                "physics_engine": "MuJoCo",
                "model_revision": REVISION,
                "model_source": SOURCE,
                "model_sha256": self.model_hash,
                "success_criterion": "cube lifted, placed at the marked target, released and settled; gripper withdrawn",
            },
            "runtime_versions": {"mujoco": mujoco.__version__, "gymnasium": gym.__version__},
        }
        self.reset(seed=0)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if set(options) - {"block_xy"}:
            raise ValueError("Only block_xy is supported in reset options")
        xy = np.asarray(
            options.get(
                "block_xy",
                np.array([0.47, -0.17])
                + (self.np_random.uniform(-0.035, 0.035, 2) if seed != 0 else 0),
            ),
            dtype=float,
        )
        if (
            xy.shape != (2,)
            or not np.all(np.isfinite(xy))
            or not (0.40 <= xy[0] <= 0.54 and -0.24 <= xy[1] <= -0.10)
        ):
            raise ValueError("block_xy must be within x=[0.40,0.54], y=[-0.24,-0.10]")
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:7], self.data.qpos[7:9] = HOME, 0.04
        address = int(self.joint.qposadr[0])
        self.data.qpos[address : address + 3] = [*xy, TABLE_Z + 0.025 + 0.002]
        self.data.qpos[address + 3 : address + 7] = [1, 0, 0, 0]
        self.data.ctrl[:7], self.data.ctrl[7] = HOME, 255
        for _ in range(250):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.pick = self.data.xpos[self.block].copy()
        self.max_height, self.settled_steps, self.steps = float(self.pick[2]), 0, 0
        self.previous_action = np.r_[HOME, 0.08]
        self.terminated = self.truncated = False
        return self.observe(), self.info()

    def step(self, action):
        if self.terminated or self.truncated:
            raise RuntimeError("Episode ended; reset before stepping again")
        action = np.asarray(action, dtype=np.float64)
        if (
            action.shape != (8,)
            or not np.isfinite(action).all()
            or not self.action_space.contains(action)
        ):
            raise ValueError(
                "Use seven absolute joint targets in rad and total finger opening in [0,0.08] m"
            )
        self.data.ctrl[:7], self.data.ctrl[7] = action[:7], action[7] / 0.08 * 255
        for _ in range(self.control_steps):
            mujoco.mj_step(self.model, self.data)
            self.max_height = max(self.max_height, float(self.data.xpos[self.block, 2]))
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1
        self.previous_action = action.copy()
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise FloatingPointError("Nonfinite simulator state; reset required")
        self.settled_steps = self.settled_steps + 1 if self._placed() else 0
        self.terminated = self.settled_steps >= 6 or bool(
            self.data.xpos[self.block, 2] < TABLE_Z - 0.08
        )
        self.truncated = self.steps >= self.max_steps and not self.terminated
        info = self.info()
        return self.observe(), float(info["success"]), self.terminated, self.truncated, info

    def _placed(self):
        position = self.data.xpos[self.block]
        return bool(
            np.linalg.norm(position[:2] - self.target[:2]) < 0.035
            and abs(position[2] - self.target[2]) < 0.014
            and np.linalg.norm(self.data.qvel[self.block_dof : self.block_dof + 3]) < 0.02
            and sum(self.data.qpos[7:9]) > 0.065
            and not self.contacts()
            and self.max_height > self.pick[2] + 0.095
            and np.linalg.norm(self.data.site_xpos[self.site] - position) > 0.12
        )

    def contacts(self):
        touching = set()
        for contact in self.data.contact:
            bodies = {
                int(self.model.geom_bodyid[contact.geom1]),
                int(self.model.geom_bodyid[contact.geom2]),
            }
            if self.block in bodies:
                touching.update(bodies & self.fingers)
        return touching

    def info(self):
        return {
            "step_index": self.steps,
            "time": self.steps * self.dt,
            "success": self.settled_steps >= 6,
            "block": self.data.xpos[self.block].copy(),
            "target": self.target.copy(),
        }

    def observe(self):
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, self.data.site_xmat[self.site])
        observation = {
            "proprio": np.r_[
                self.data.qpos[:9],
                self.data.qvel[:9],
                self.data.site_xpos[self.site],
                quat[[1, 2, 3, 0]],
            ],
            "previous_action": self.previous_action.copy(),
            "time": np.array([self.steps * self.dt]),
        }
        if self.observation_mode == "rgb":
            observation.update(self.render_cameras())
        return observation

    def render_cameras(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
            self.render_options = mujoco.MjvOption()
            self.render_options.geomgroup[3] = 0
        frames = {}
        for name in CAMERAS:
            self.renderer.update_scene(self.data, camera=name, scene_option=self.render_options)
            frames[name] = self.renderer.render().copy()
        return frames

    def render(self):
        return self.render_cameras()["overhead"]

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
