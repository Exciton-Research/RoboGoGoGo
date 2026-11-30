"""Native goal changes must preserve physical inputs and evaluate the right cube."""

import os
import sys

import numpy as np
import pytest

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

pytest.importorskip("mujoco")
pytest.importorskip("gymnasium")

from robogogogo.workbench.backends import make_environment
from robogogogo.workbench.contracts import TaskConfig


def test_goal_hook_switches_predicate_without_changing_scene():
    env = make_environment(
        TaskConfig(
            "gymnasium",
            "robogogogo.environments.color_reach:RoboGoGoGoColorReach-v0",
            "Reach above the red cube.",
            robots=("PlanarArm2",),
            control_hz=20,
            kwargs={
                "state_keys": ["proprio"],
                "image_keys": {"scene": "rgb"},
                "success_key": "success",
            },
        )
    )
    try:
        inputs = []
        for color in ("red", "blue"):
            observation = env.reset(18)
            env.configure_episode_goal(f"Reach above the {color} cube.")
            inputs.append(observation)
            assert env.spec.config.instruction == f"Reach above the {color} cube."
            assert env.spec.config.kwargs["target_color"] == color
            for _ in range(80):
                info = env.env.unwrapped.info()
                action = np.clip((info["target_xy"] - observation.state[-2:]) * 0.6 / 0.03, -1, 1)
                result = env.step(action)
                observation = result.observation
                if result.terminated:
                    break
            assert result.success is True
            assert env.env.unwrapped.info()["reached_color"] == color
        np.testing.assert_array_equal(inputs[0].images["scene"], inputs[1].images["scene"])
        np.testing.assert_array_equal(inputs[0].state, inputs[1].state)
        assert inputs[0].state.shape == (6,)
        env.reset(18)
        assert env.spec.config.instruction == "Reach above the blue cube."
        env.configure_episode_goal("Pick up the plate")
        assert env.spec.config.instruction == "Reach above the blue cube."
    finally:
        env.close()
