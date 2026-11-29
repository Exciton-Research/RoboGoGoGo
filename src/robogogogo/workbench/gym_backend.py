"""Adapter for Gymnasium environments with vector continuous actions.

Explicit state_keys/image_keys select Dict observations. Flat Box observations
are accepted directly. No privileged info fields are supplied to policies.
"""

import copy

import numpy as np

from .contracts import EnvironmentSpec, Observation, StepResult


class GymEnvironment:
    def __init__(self, config):
        import gymnasium as gym

        if config.cameras:
            raise ValueError("Gym cameras are selected by image_keys or render_camera in kwargs")
        self.config, self.steps = config, 0
        kwargs = copy.deepcopy(config.kwargs)
        self.state_keys = tuple(kwargs.pop("state_keys", ()))
        self.image_keys = dict(kwargs.pop("image_keys", {}))
        self.render_camera = kwargs.pop("render_camera", None)
        self.semantics = kwargs.pop("action_semantics", None)
        if not self.semantics:
            raise ValueError("Gym tasks must explicitly declare action_semantics")
        self.env = gym.make(config.task, **kwargs)
        if (
            not isinstance(self.env.action_space, gym.spaces.Box)
            or len(self.env.action_space.shape) != 1
        ):
            self.env.close()
            raise ValueError("This Gym adapter supports one-dimensional continuous Box actions")

    def reset(self, seed):
        if type(seed) is not int or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        import gymnasium as gym

        raw, _ = self.env.reset(seed=seed)
        native_dt = getattr(self.env.unwrapped, "dt", None)
        if native_dt is not None and not np.isclose(
            float(native_dt), 1 / self.config.control_hz, atol=1e-8, rtol=0
        ):
            raise ValueError("Configured control_hz does not match the native Gym timestep")
        self.steps, self.ended = 0, False
        state, images = self._convert(raw)
        space = self.env.action_space
        self.spec = EnvironmentSpec(
            config=self.config,
            backend_version=gym.__version__,
            state_names=tuple(f"state_{i}" for i in range(state.size)),
            action_names=tuple(f"action_{i}" for i in range(space.shape[0])),
            action_low=tuple(map(float, space.low)),
            action_high=tuple(map(float, space.high)),
            action_semantics=self.semantics,
            camera_shapes={k: tuple(v.shape) for k, v in images.items()},
        )
        observation = Observation(state, images, 0.0)
        observation.validate(self.spec)
        return observation

    def _convert(self, raw):
        if isinstance(raw, dict):
            if not self.state_keys:
                raise ValueError("Dict observations require an explicit state_keys allowlist")
            state = np.concatenate([np.asarray(raw[k]).ravel() for k in self.state_keys])
            images = {name: np.asarray(raw[key]).copy() for name, key in self.image_keys.items()}
        else:
            state, images = np.asarray(raw).ravel(), {}
        if self.render_camera:
            images[self.render_camera] = np.asarray(self.env.render()).copy()
        return state.astype(np.float32), images

    def step(self, action):
        if self.ended:
            raise RuntimeError("Reset the environment before stepping")
        action = self.spec.validate_action(action).astype(self.env.action_space.dtype)
        raw, reward, terminated, truncated, info = self.env.step(action)
        self.steps += 1
        truncated = bool(truncated) or self.steps >= self.config.max_steps
        self.ended = bool(terminated) or truncated
        state, images = self._convert(raw)
        observation = Observation(state, images, self.steps / self.config.control_hz)
        observation.validate(self.spec)
        success = info.get("is_success")
        if success is not None and not isinstance(success, (bool, np.bool_)):
            raise ValueError("Gym is_success must be boolean when provided")
        return StepResult(
            observation,
            float(reward),
            bool(terminated),
            truncated,
            None if success is None else bool(success),
        )

    def close(self):
        self.env.close()
