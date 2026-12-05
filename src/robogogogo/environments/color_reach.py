"""Paired language-goal reaching with a physical planar arm and two colored cubes.

The camera and robot state are identical when only the instruction changes.
Object poses are exposed solely in info for an explicit teacher/evaluator.
"""

import hashlib

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
from gymnasium.envs.registration import register, registry

REVISION = "color-reach-v1"
INSTRUCTIONS = {color: f"Reach above the {color} cube." for color in ("red", "blue")}
PROPRIO_NAMES = (
    "arm.joint0.position",
    "arm.joint1.position",
    "arm.joint0.velocity",
    "arm.joint1.velocity",
    "eef.x",
    "eef.y",
)
ACTION_SEMANTICS = {
    "representation": "eef_delta_position",
    "frame": "world_xy",
    "units": ["normalized", "normalized"],
    "scale_metres": 0.03,
    "control_hz": 20,
    "controller": "planar elbow-positive inverse kinematics and native position actuators",
}
XML = """<mujoco model="paired_color_reach">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual><global offwidth="512" offheight="512"/><headlight ambient="0.5 0.5 0.5" diffuse="0.7 0.7 0.7"/></visual>
  <default><joint damping="3" armature="0.03"/><geom friction="0.8 0.01 0.0001" condim="3"/></default>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="table" type="plane" size="1.2 1.2 0.01" rgba="0.82 0.82 0.80 1"/>
    <camera name="scene" pos="-0.12 0 1.7" fovy="45"/>
    <body name="base" pos="-0.45 0 0.15">
      <geom type="cylinder" size="0.04 0.05" rgba="0.3 0.33 0.35 1"/>
      <body name="upper">
        <joint name="q0" type="hinge" axis="0 0 1" range="-2.8 2.8" limited="true"/>
        <geom type="capsule" fromto="0 0 0 0.35 0 0" size="0.014" mass="0.3" rgba="0.35 0.38 0.4 1"/>
        <body name="forearm" pos="0.35 0 0">
          <joint name="q1" type="hinge" axis="0 0 1" range="0.15 2.9" limited="true"/>
          <geom type="capsule" fromto="0 0 0 0.35 0 0" size="0.014" mass="0.2" rgba="0.5 0.52 0.54 1"/>
          <body name="hand" pos="0.35 0 0"><geom type="sphere" size="0.022" mass="0.04" rgba="0.15 0.6 0.2 1"/><site name="eef" size="0.004"/></body>
        </body>
      </body>
    </body>
    <body name="red" pos="0 0.22 0.035"><freejoint name="red_free"/><geom type="box" size="0.035 0.035 0.035" mass="0.08" rgba="0.9 0.08 0.06 1"/></body>
    <body name="blue" pos="0 -0.22 0.035"><freejoint name="blue_free"/><geom type="box" size="0.035 0.035 0.035" mass="0.08" rgba="0.04 0.15 0.95 1"/></body>
  </worldbody>
  <actuator><position joint="q0" kp="80" ctrlrange="-2.8 2.8"/><position joint="q1" kp="80" ctrlrange="0.15 2.9"/></actuator>
</mujoco>"""


def instruction_color(instruction):
    normal = " ".join(str(instruction).lower().strip().rstrip(".").split())
    return next(
        (color for color, text in INSTRUCTIONS.items() if normal == text.lower().rstrip(".")), None
    )


def inverse_kinematics(xy):
    relative = np.asarray(xy, dtype=float) - [-0.45, 0]
    radius = np.linalg.norm(relative)
    if radius < 1e-8:
        relative = np.array([0.2, 0.0])
    else:
        relative *= np.clip(radius, 0.2, 0.675) / radius
    r = np.linalg.norm(relative)
    elbow = 2 * np.arccos(np.clip(r / 0.7, -1, 1))
    shoulder = np.arctan2(relative[1], relative[0]) - elbow / 2
    return np.clip([shoulder, elbow], [-2.8, 0.15], [2.8, 2.9])


class ColorReachEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, *, target_color="red", max_steps=400, width=64, height=64, render_mode=None):
        if target_color not in INSTRUCTIONS or render_mode not in (None, "rgb_array"):
            raise ValueError("Choose target_color red/blue and optional rgb_array rendering")
        if (
            type(max_steps) is not int
            or max_steps < 1
            or any(type(v) is not int or not 32 <= v <= 512 for v in (width, height))
        ):
            raise ValueError("Use positive steps and camera dimensions between 32 and 512")
        self.target_color, self.max_steps = target_color, max_steps
        self.width, self.height, self.render_mode = width, height, render_mode
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data = mujoco.MjData(self.model)
        self.renderer = None
        self.site = self.model.site("eef").id
        self.object_bodies = {color: self.model.body(color).id for color in INSTRUCTIONS}
        self.object_qpos = {
            color: int(self.model.joint(f"{color}_free").qposadr[0]) for color in INSTRUCTIONS
        }
        self.action_space = spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        self.observation_space = spaces.Dict(
            {
                "proprio": spaces.Box(-np.inf, np.inf, (6,), dtype=np.float32),
                "rgb": spaces.Box(0, 255, (height, width, 3), dtype=np.uint8),
            }
        )
        self.dt = 0.05
        self.workbench_spec = {
            "instruction": INSTRUCTIONS[self.target_color],
            "action_names": ["eef.delta_x", "eef.delta_y"],
            "action_semantics": ACTION_SEMANTICS,
            "observation_names": {"proprio": list(PROPRIO_NAMES)},
            "task_metadata": {
                "benchmark": REVISION,
                "privileged_state": False,
                "model_sha256": hashlib.sha256(XML.encode()).hexdigest(),
                "policy_observations": "RGB and robot proprioception only; no object poses or goal flags",
                "success_criterion": "EEF within 0.04 m XY of the instructed cube for three consecutive steps; reaching the other cube terminates as failure",
                "goal_instructions": INSTRUCTIONS,
            },
            "runtime_versions": {"mujoco": mujoco.__version__, "gymnasium": gym.__version__},
        }
        self.ended = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options:
            raise ValueError("Layouts are selected by seed; use target_color for the goal")
        mujoco.mj_resetData(self.model, self.data)
        positions = [
            np.array(
                [self.np_random.uniform(-0.14, 0.16), sign * self.np_random.uniform(0.16, 0.31)]
            )
            for sign in (1, -1)
        ]
        if self.np_random.random() < 0.5:
            positions.reverse()
        initial = [self.np_random.uniform(-0.14, 0.04), self.np_random.uniform(-0.04, 0.04)]
        self.data.qpos[:2] = inverse_kinematics(initial)
        self.data.ctrl[:] = self.data.qpos[:2]
        for color, xy in zip(INSTRUCTIONS, positions, strict=True):
            index = self.object_qpos[color]
            self.data.qpos[index : index + 3] = [*xy, 0.037]
            self.data.qpos[index + 3 : index + 7] = [1, 0, 0, 0]
        for _ in range(100):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.steps, self.ended = 0, False
        self.dwell = {color: 0 for color in INSTRUCTIONS}
        return self.observe(), self.info()

    def configure_episode_goal(self, instruction):
        color = instruction_color(instruction)
        if color is None:
            return None  # Arbitrary text remains a custom goal without this evaluator.
        self.target_color = color
        self.workbench_spec["instruction"] = INSTRUCTIONS[color]
        return {"instruction": INSTRUCTIONS[color], "kwargs": {"target_color": color}}

    def step(self, action):
        if self.ended:
            raise RuntimeError("Reset before stepping a completed episode")
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action) or not np.isfinite(action).all():
            raise ValueError("Use two finite normalized world-XY delta commands in [-1,1]")
        position = self.data.site_xpos[self.site, :2].copy()
        self.data.ctrl[:] = inverse_kinematics(position + action * 0.03)
        for _ in range(25):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1
        for color in INSTRUCTIONS:
            distance = np.linalg.norm(
                self.data.site_xpos[self.site, :2] - self.data.xpos[self.object_bodies[color], :2]
            )
            self.dwell[color] = self.dwell[color] + 1 if distance < 0.04 else 0
        reached = next((color for color in INSTRUCTIONS if self.dwell[color] >= 3), None)
        terminated, truncated = (
            reached is not None,
            self.steps >= self.max_steps and reached is None,
        )
        self.ended = terminated or truncated
        info = self.info()
        return self.observe(), float(info["success"]), terminated, truncated, info

    def info(self):
        return {
            "success": self.dwell[self.target_color] >= 3 if hasattr(self, "dwell") else False,
            "target_xy": self.data.xpos[self.object_bodies[self.target_color], :2].copy(),
            "object_xy": {
                color: self.data.xpos[body, :2].copy() for color, body in self.object_bodies.items()
            },
            "target_color": self.target_color,
            "reached_color": next(
                (color for color in INSTRUCTIONS if getattr(self, "dwell", {}).get(color, 0) >= 3),
                None,
            ),
        }

    def observe(self):
        return {
            "proprio": np.r_[
                self.data.qpos[:2], self.data.qvel[:2], self.data.site_xpos[self.site, :2]
            ].astype(np.float32),
            "rgb": self.render(),
        }

    def render(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        self.renderer.update_scene(self.data, camera="scene")
        return self.renderer.render().copy()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


if "RoboGoGoGoColorReach-v0" not in registry:
    register(
        id="RoboGoGoGoColorReach-v0",
        entry_point="robogogogo.environments.color_reach:ColorReachEnv",
    )
