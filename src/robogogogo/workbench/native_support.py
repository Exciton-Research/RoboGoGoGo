"""Small shared recorder boundary for native continuous-control simulators."""

import numpy as np

from .contracts import EnvironmentSpec, Observation, StepResult


def flatten_state(values):
    arrays = [(name, np.asarray(value)) for name, value in values.items()]
    return (
        np.concatenate([value.reshape(-1) for _, value in arrays]).astype(np.float32),
        tuple(f"{name}.{i}" for name, value in arrays for i in range(value.size)),
    )


class NativeRecorderBoundary:
    def declare(
        self,
        state,
        names,
        images,
        low,
        high,
        semantics,
        version,
        metadata,
        *,
        actions=None,
        versions=None,
    ):
        self.steps = 0
        self.ended = False
        self.spec = EnvironmentSpec(
            config=self.config,
            backend_version=version,
            state_names=tuple(names),
            action_names=tuple(actions or [f"native_control.{i}" for i in range(len(low))]),
            action_low=tuple(map(float, low)),
            action_high=tuple(map(float, high)),
            action_semantics=semantics,
            camera_shapes={name: tuple(image.shape) for name, image in images.items()},
            runtime_versions=versions or {},
            task_metadata=metadata,
        )
        return self.observation(state, images)

    def observation(self, state, images):
        result = Observation(
            np.asarray(state, dtype=np.float32).reshape(-1),
            {name: np.asarray(image).copy() for name, image in images.items()},
            self.steps / self.config.control_hz,
        )
        result.validate(self.spec)
        return result

    def result(self, state, images, reward, *, terminated=False, truncated=False, success=None):
        self.steps += 1
        truncated = bool(truncated) or self.steps >= self.config.max_steps
        self.ended = bool(terminated) or truncated
        if not np.isfinite(reward):
            raise ValueError("Native simulator returned a non-finite reward")
        return StepResult(
            self.observation(state, images), float(reward), bool(terminated), truncated, success
        )

    def action(self, value):
        if self.ended:
            raise RuntimeError("Reset the environment before stepping")
        return self.spec.validate_action(value)
