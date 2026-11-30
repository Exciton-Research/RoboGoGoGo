"""Shared contracts; no simulator, model framework, or browser imports."""

from dataclasses import asdict, dataclass, field
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class TaskConfig:
    backend: str
    task: str
    instruction: str
    robots: tuple[str, ...] = ()
    control_hz: int = 20
    max_steps: int = 400
    cameras: tuple[str, ...] = ()
    camera_size: tuple[int, int] = (128, 128)  # height, width
    kwargs: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.kwargs, dict):
            raise ValueError("Backend kwargs must be an object")
        if any(
            not isinstance(v, str) or not v.strip()
            for v in (self.backend, self.task, self.instruction, *self.robots, *self.cameras)
        ):
            raise ValueError("Backend, task, instruction, robots, and cameras need nonempty names")
        if any(type(v) is not int or v < 1 for v in (self.control_hz, self.max_steps)):
            raise ValueError("Control rate and step limit must be positive integers")
        if len(self.camera_size) != 2 or any(type(v) is not int or v < 1 for v in self.camera_size):
            raise ValueError("Camera size must contain positive height and width")
        if len(set(self.cameras)) != len(self.cameras):
            raise ValueError("Camera names must be distinct")

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        for key in ("robots", "cameras", "camera_size"):
            if key in value:
                if not isinstance(value[key], (list, tuple)):
                    raise ValueError(f"{key} must be a list")
                value[key] = tuple(value[key])
        return cls(**value)

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class EnvironmentSpec:
    config: TaskConfig
    backend_version: str
    state_names: tuple[str, ...]
    action_names: tuple[str, ...]
    action_low: tuple[float, ...]
    action_high: tuple[float, ...]
    action_semantics: dict
    camera_shapes: dict[str, tuple[int, int, int]]
    runtime_versions: dict[str, str] = field(default_factory=dict)
    task_metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        low, high = np.asarray(self.action_low), np.asarray(self.action_high)
        if (
            not self.state_names
            or not self.action_names
            or low.shape != high.shape
            or low.shape != (len(self.action_names),)
            or not np.isfinite(low).all()
            or not np.isfinite(high).all()
            or (low > high).any()
        ):
            raise ValueError("Invalid continuous action or state specification")
        if len(set(self.state_names)) != len(self.state_names) or len(
            set(self.action_names)
        ) != len(self.action_names):
            raise ValueError("State and action feature names must be distinct")

    def validate_action(self, value):
        action = np.asarray(value, dtype=np.float64)
        if (
            action.shape != (len(self.action_names),)
            or not np.isfinite(action).all()
            or (action < self.action_low).any()
            or (action > self.action_high).any()
        ):
            raise ValueError(
                "Policy action does not match this environment's bounds and dimensions"
            )
        return action.copy()

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        value["config"] = TaskConfig.from_dict(value["config"])
        for key in ("state_names", "action_names", "action_low", "action_high"):
            value[key] = tuple(value[key])
        value["camera_shapes"] = {k: tuple(v) for k, v in value["camera_shapes"].items()}
        return cls(**value)


@dataclass(frozen=True)
class Observation:
    state: np.ndarray
    images: dict[str, np.ndarray]
    timestamp: float

    def validate(self, spec):
        if self.state.shape != (len(spec.state_names),) or not np.isfinite(self.state).all():
            raise ValueError("Observation state does not match the environment specification")
        if not np.isfinite(self.timestamp) or self.timestamp < 0:
            raise ValueError("Invalid simulation timestamp")
        if self.images.keys() != spec.camera_shapes.keys():
            raise ValueError("Observation cameras do not match the environment specification")
        for key, shape in spec.camera_shapes.items():
            image = self.images[key]
            if image.shape != shape or image.dtype != np.uint8:
                raise ValueError(f"Camera {key} must supply HWC uint8 RGB at its declared size")


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    reward: float
    terminated: bool
    truncated: bool
    success: bool | None  # None means the backend does not define task success.
    diagnostics: dict = field(default_factory=dict)  # Never included in policy observations.


class Environment(Protocol):
    spec: EnvironmentSpec

    def reset(self, seed: int) -> Observation: ...
    def step(self, action: np.ndarray) -> StepResult: ...
    def close(self): ...


class Policy(Protocol):
    def act(self, observation: Observation, *, instruction: str) -> np.ndarray: ...


EEF_STATE_NAMES = (
    "eef.x",
    "eef.y",
    "eef.z",
    "eef.rx",
    "eef.ry",
    "eef.rz",
    "gripper.0",
    "gripper.1",
)


def eef_state(raw):
    """Native fixed-Panda EEF position, xyzw orientation and two finger positions."""
    position = np.asarray(raw["robot0_eef_pos"], dtype=np.float64)
    quaternion = np.asarray(raw["robot0_eef_quat"], dtype=np.float64)
    gripper = np.asarray(raw["robot0_gripper_qpos"], dtype=np.float64)
    if (
        position.shape != (3,)
        or quaternion.shape != (4,)
        or gripper.shape != (2,)
        or not np.isclose(np.linalg.norm(quaternion), 1, atol=1e-4)
    ):
        raise ValueError(
            "EEF policy state requires a position, unit xyzw quaternion and two Panda fingers"
        )
    w = np.clip(quaternion[3], -1, 1)
    denominator = np.sqrt(max(1 - w * w, 0))
    rotation = (
        quaternion[:3] * (2 * np.arccos(w) / denominator) if denominator > 1e-10 else np.zeros(3)
    )
    return np.concatenate((position, rotation, gripper)).astype(np.float32)
