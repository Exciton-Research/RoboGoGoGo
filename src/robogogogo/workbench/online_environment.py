"""Headless Gymnasium learning boundary over the native RoboGoGoGo adapters."""

import copy
from contextlib import contextmanager
from dataclasses import replace

import gymnasium as gym
import numpy as np
from robogogogo_sdk.online import PROFILE, RUNTIME, environment_contract, fingerprint

from .backends import make_environment
from .contracts import TaskConfig


def training_config(value):
    config = TaskConfig.from_dict(value)
    if config.backend not in {"robosuite", "gym-robotics"}:
        raise ValueError("Online training requires a supported native manipulation backend")
    if config.backend == "gym-robotics" and config.task.startswith(("AntMaze_", "PointMaze_")):
        raise ValueError("Choose a robot manipulation task")
    kwargs = copy.deepcopy(config.kwargs)
    if config.backend == "robosuite" and config.task.startswith("PickPlace"):
        kwargs.setdefault("physics", {"observations": False})
    if "physics" in kwargs:
        from robogogogo_sdk.physics import settings

        kwargs["physics"] = settings(kwargs["physics"])
    if config.backend == "robosuite":
        if kwargs.get("policy_profile"):
            raise ValueError(
                "Choose a native robot task, without a pretrained-policy controller override"
            )
        kwargs.update(state_mode="object", reset_mode="reuse")
        kwargs.setdefault("reward_shaping", True)
    return replace(config, cameras=(), kwargs=kwargs)


class OnlineEnvironment(gym.Env):
    """Native task rewards, explicit seeds, terminal observations and no training RGB."""

    def __init__(self, config):
        self.config = training_config(config)
        self._native_rng_state = np.random.RandomState(0).get_state()
        with self._native_random():
            self.native = make_environment(self.config)
        self.steps = 0
        try:
            with self._native_random():
                initial = self.native.reset(0)
            self.specification = self.native.spec
            low, high = self.specification.action_low, self.specification.action_high
            self.action_space = gym.spaces.Box(
                np.array(low, np.float32), np.array(high, np.float32)
            )
            self.goal = (
                self.config.backend == "gym-robotics"
                and isinstance(getattr(self.native, "last_native_observation", None), dict)
                and {"observation", "achieved_goal", "desired_goal"}
                <= self.native.last_native_observation.keys()
            )
            if self.goal:
                raw = self.native.last_native_observation
                self.goal_shapes = {
                    k: list(np.asarray(raw[k]).shape)
                    for k in ("observation", "achieved_goal", "desired_goal")
                }
                self.observation_space = gym.spaces.Dict(
                    {
                        k: gym.spaces.Box(-np.inf, np.inf, shape=tuple(shape), dtype=np.float32)
                        for k, shape in self.goal_shapes.items()
                    }
                )
            else:
                self.goal_shapes = {}
                self.observation_space = gym.spaces.Box(
                    -np.inf, np.inf, shape=initial.state.shape, dtype=np.float32
                )
        except BaseException:
            self.native.close()
            raise

    @contextmanager
    def _native_random(self):
        # Some native reset paths seed legacy NumPy globals. Keep that state
        # inside the environment, including when a single worker shares the
        # learner process; replay sampling must retain its own RNG stream.
        learner_state = np.random.get_state()
        np.random.set_state(self._native_rng_state)
        try:
            yield
        finally:
            self._native_rng_state = np.random.get_state()
            np.random.set_state(learner_state)

    def definition(self):
        spec = self.specification.to_dict()
        return {
            "schema": "robogogogo-online-environment-v1",
            "profile": PROFILE,
            "environment_spec": spec,
            "contract_sha256": fingerprint(environment_contract(spec)),
            "task_config": self.config.to_dict(),
            "observation_kind": "goal" if self.goal else "state",
            "goal_shapes": self.goal_shapes,
            "runtime_versions": RUNTIME,
            "termination": (
                "first native success or native/declared horizon"
                if self.config.backend == "robosuite"
                else "native terminated/truncated flags or declared horizon; success alone does not end a goal episode"
            ),
            "reward": {
                "source": "native simulator",
                "shaped": (
                    bool(self.config.kwargs.get("reward_shaping", False))
                    if self.config.backend == "robosuite"
                    else None
                ),
            },
            "uses_privileged_simulator_state": True,
        }

    def _observation(self, observation):
        if self.goal:
            return {
                k: np.asarray(self.native.last_native_observation[k], dtype=np.float32).copy()
                for k in self.goal_shapes
            }
        return observation.state.copy()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        actual = int(self.np_random.integers(0, 100000)) if seed is None else seed
        with self._native_random():
            obs = self.native.reset(actual)
        if fingerprint(environment_contract(self.native.spec.to_dict())) != fingerprint(
            environment_contract(self.specification.to_dict())
        ):
            raise ValueError("Native learning contract changed after reset")
        from .physics import PhysicsSummary

        self.episode_seed = actual
        self.physical_summary = PhysicsSummary(self.config.control_hz)
        self.physical_summary.observe(getattr(self.native, "last_physics", None))
        self.steps = 0
        return self._observation(obs), {
            "episode_seed": actual,
            **(
                {"physics": self.native.last_physics}
                if getattr(self.native, "last_physics", None) is not None
                else {}
            ),
        }

    def step(self, action):
        with self._native_random():
            result = self.native.step(action)
        if not np.isfinite(result.reward):
            raise ValueError("Native reward must be finite")
        self.steps += 1
        self.physical_summary.observe(result.diagnostics.get("physics"))
        return (
            self._observation(result.observation),
            result.reward,
            result.terminated,
            result.truncated,
            {
                "is_success": result.success,
                "native_success": result.success,
                "diagnostics": result.diagnostics,
                **(
                    {
                        "physical_episode": {
                            "seed": self.episode_seed,
                            "physics": self.physical_summary.to_dict(),
                        }
                    }
                    if (result.terminated or result.truncated) and self.physical_summary.value
                    else {}
                ),
            },
        )

    def compute_reward(self, achieved_goal, desired_goal, info):
        if not self.goal:
            raise ValueError("HER requires a native goal reward function")
        return self.native.env.unwrapped.compute_reward(achieved_goal, desired_goal, info)

    def close(self):
        self.native.close()


def make_online_environment(config):
    return OnlineEnvironment(config)
