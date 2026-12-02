"""Optional RaiSim2 SDK bridge; requires the user's licensed native installation."""

import os
import sys
from pathlib import Path

import numpy as np

from .native_support import NativeRecorderBoundary, flatten_state

SETUP_MESSAGE = (
    "RaiSim2 requires its licensed SDK, activation.raisim and built raisimpy bindings. "
    "Set ROBOGOGOGO_RAISIM_PYTHON to that Python, RAISIM_LOCAL_INSTALL_ROOT to the SDK root, "
    "and RAISIM_ACTIVATION_KEY if the key is outside ~/.raisim. See the Simulators page and docs/simulator-backends.md. "
    "Existing runtimes and recordings were left intact."
)


def activation_key():
    return Path(
        os.environ.get("RAISIM_ACTIVATION_KEY", str(Path.home() / ".raisim/activation.raisim"))
    ).expanduser()


class RaiSimEnvironment(NativeRecorderBoundary):
    def __init__(self, config):
        if config.task != "ANYmalJointTorque-v1" or config.robots != ("ANYmal",):
            raise ValueError("Choose the RaiSim2 ANYmalJointTorque-v1 scene")
        if config.kwargs or config.cameras not in ((), ("scene",)):
            raise ValueError("RaiSim2 ANYmal uses its declared torque controller and scene camera")
        self.config, self.viewer, self.world, self.robot = config, None, None, None

    def state(self):
        return flatten_state(
            {
                "generalized_coordinate": self.robot.getGeneralizedCoordinate(),
                "generalized_velocity": self.robot.getGeneralizedVelocity(),
            }
        )

    def images(self):
        if self.viewer is None:
            return {}
        if not self.viewer.render():
            raise RuntimeError("RaiSim2 native renderer stopped")
        return {"scene": np.asarray(self.viewer.readRgba())[:, :, :3].copy()}

    def reset(self, seed):
        if type(seed) is not int or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        self.close()
        if not activation_key().is_file():
            raise RuntimeError(SETUP_MESSAGE)
        root = Path(os.environ.get("RAISIM_LOCAL_INSTALL_ROOT", "")).expanduser()
        urdf = root / "rsc/anymal/urdf/anymal.urdf"
        if not root.is_absolute() or not urdf.is_file():
            raise RuntimeError(SETUP_MESSAGE)
        try:
            import raisimpy as raisim
        except ImportError as error:
            raise RuntimeError(SETUP_MESSAGE) from error
        raisim.World.setActivationKey(str(activation_key()))
        self.world = raisim.World()
        self.world.setTimeStep(1 / (self.config.control_hz * 10))
        self.world.addGround()
        self.robot = self.world.addArticulatedSystem(str(urdf))
        initial = np.array(
            [
                0,
                0,
                0.54,
                1,
                0,
                0,
                0,
                0.03,
                0.4,
                -0.8,
                -0.03,
                0.4,
                -0.8,
                0.03,
                -0.4,
                0.8,
                -0.03,
                -0.4,
                0.8,
            ]
        )
        self.robot.setGeneralizedCoordinate(initial)
        self.robot.setGeneralizedVelocity(np.zeros(18))
        if self.config.cameras:
            if not getattr(raisim, "hasRayrai", False):
                raise RuntimeError(
                    "Build RaiSim2 with Rayrai for native RGB recording; physics-only bindings do not supply images"
                )
            if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
                os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
            self.viewer = raisim.rayrai.RayraiWindow(
                self.world, self.config.camera_size[1], self.config.camera_size[0], visible=False
            )
        state, names = self.state()
        return self.declare(
            state,
            names,
            self.images(),
            [-25] * 12,
            [25] * 12,
            {
                "representation": "joint_torque",
                "units": "Nm",
                "frame": "native ANYmal actuated joint order",
                "floating_base": "six unactuated generalized forces fixed at zero",
                "physics_substeps": 10,
            },
            str(getattr(raisim, "__version__", "SDK version unspecified")),
            {
                "native_task": self.config.task,
                "uses_instruction": False,
                "success_evaluator": None,
                "observation_scope": "Native generalized coordinates/velocities; no standing or locomotion policy supplied",
                "validation": "SDK interface reviewed; native execution requires a licensed local runtime",
            },
            actions=[f"joint.torque.{i}" for i in range(12)],
            versions={"raisimpy": str(getattr(raisim, "__version__", "unknown"))},
        )

    def step(self, action):
        self.robot.setGeneralizedForce(np.r_[np.zeros(6), self.action(action)])
        for _ in range(10):
            self.world.integrate()
        state, _ = self.state()
        return self.result(state, self.images(), 0.0)

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        self.robot, self.world = None, None
