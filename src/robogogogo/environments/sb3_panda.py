"""Native Panda-Gym v3 tasks with the released RL Zoo time/goal observation contract."""

import copy
from importlib import import_module
from importlib.metadata import version

import gymnasium as gym

from ..workbench.sb3_panda import PROFILES, STATE_KEYS, VERSIONS, action_semantics, state_names


class PandaPolicyEnv(gym.Wrapper):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}

    def __init__(self, task, render_mode="rgb_array", render_width=480, render_height=320):
        from sb3_contrib.common.wrappers import TimeFeatureWrapper

        import_module("panda_gym")

        if task not in PROFILES:
            raise ValueError("Choose a supported RL Zoo Panda task")
        for name, expected in VERSIONS.items():
            if version(name) != expected:
                raise ValueError(f"RL Zoo Panda environment requires {name}=={expected}")
        if render_mode != "rgb_array" or any(
            type(v) is not int or not 32 <= v <= 1024 for v in (render_width, render_height)
        ):
            raise ValueError("Choose RGB rendering with camera dimensions between 32 and 1024")
        native = gym.make(
            f"Panda{task}-v3",
            render_mode=render_mode,
            renderer="Tiny",
            render_width=render_width,
            render_height=render_height,
        )
        # Upstream TimeFeatureWrapper mutates its input observation space. Own a
        # copy so the native passive checker still sees its unmodified contract.
        boundary = gym.Wrapper(native)
        boundary.observation_space = copy.deepcopy(native.observation_space)
        super().__init__(TimeFeatureWrapper(boundary))
        self.dt = native.unwrapped.sim.dt
        dimensions = PROFILES[task]["action_dim"]
        self.workbench_spec = {
            "instruction": PROFILES[task]["instruction"],
            "action_names": ["eef.delta_x", "eef.delta_y", "eef.delta_z"]
            + (["gripper.delta_width"] if dimensions == 4 else []),
            "action_semantics": action_semantics(task),
            "observation_names": state_names(task),
            "runtime_versions": {**VERSIONS, "torch": version("torch")},
            "task_metadata": {
                "native_task": f"Panda{task}-v3",
                "training_task": f"Panda{task}-v1",
                "goal_type": "numeric_position",
                "native_episode_limit": 50,
                "time_feature_horizon": 50,
                "state_keys": list(STATE_KEYS),
                "uses_instruction": False,
                "observation_scope": "Simulator robot/object state, numeric goals and remaining-time feature. RGB is recorded for inspection only.",
                "success_criterion": "Native Panda-Gym is_success; object/target distance below 0.05 m",
                "time_feature": "1 - native episode step / 50",
            },
        }
        native.unwrapped.workbench_spec = self.workbench_spec
        native.unwrapped.dt = self.dt


for _task in PROFILES:
    gym.register(
        f"RoboGoGoGoPanda{_task}-v0",
        entry_point=PandaPolicyEnv,
        kwargs={"task": _task},
        max_episode_steps=None,
    )
