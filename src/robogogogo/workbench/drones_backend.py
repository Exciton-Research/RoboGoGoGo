"""Native gym-pybullet-drones motor controls and CPU RGB rendering."""

from importlib.metadata import version

import numpy as np

from .native_support import NativeRecorderBoundary


class DronesEnvironment(NativeRecorderBoundary):
    def __init__(self, config):
        if (
            config.task != "CtrlAviary"
            or len(config.robots) != 1
            or config.robots[0] not in ("CF2X", "CF2P", "RACE")
        ):
            raise ValueError("Choose native CtrlAviary with one CF2X, CF2P or RACE quadrotor")
        if config.kwargs or config.cameras not in ((), ("scene",)) or 240 % config.control_hz:
            raise ValueError(
                "Drone control_hz must divide the native 240 Hz physics rate; camera is scene"
            )
        self.config, self.env = config, None

    def images(self):
        if not self.config.cameras:
            return {}
        import pybullet as p

        height, width = self.config.camera_size
        view = p.computeViewMatrixFromYawPitchRoll((0, 0, 0.6), 1.5, 45, -25, 0, 2)
        projection = p.computeProjectionMatrixFOV(55, width / height, 0.02, 20)
        _, _, rgba, _, _ = p.getCameraImage(
            width,
            height,
            viewMatrix=view,
            projectionMatrix=projection,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=self.env.CLIENT,
        )
        return {
            "scene": np.asarray(rgba, dtype=np.uint8).reshape(height, width, 4)[:, :, :3].copy()
        }

    def reset(self, seed):
        from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
        from gym_pybullet_drones.utils.enums import DroneModel

        if type(seed) is not int or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        self.close()
        rng = np.random.default_rng(seed)
        self.env = CtrlAviary(
            drone_model=DroneModel(self.config.robots[0].lower()),
            num_drones=1,
            initial_xyzs=np.array([[rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), 1.0]]),
            pyb_freq=240,
            ctrl_freq=self.config.control_hz,
            gui=False,
            record=False,
            user_debug_gui=False,
        )
        raw, _ = self.env.reset(seed=seed)
        names = (
            [f"position.{a}" for a in "xyz"]
            + [f"quaternion.{a}" for a in "xyzw"]
            + [f"rpy.{a}" for a in "xyz"]
            + [f"linear_velocity.{a}" for a in "xyz"]
            + [f"angular_velocity.{a}" for a in "xyz"]
            + [f"motor.rpm.{i}" for i in range(4)]
        )
        return self.declare(
            raw.reshape(-1),
            names,
            self.images(),
            self.env.action_space.low.reshape(-1),
            self.env.action_space.high.reshape(-1),
            {
                "representation": "rotor_speed_targets",
                "units": "RPM",
                "frame": "native drone motor order",
                "physics_hz": 240,
                "physics_substeps": 240 // self.config.control_hz,
            },
            version("gym-pybullet-drones"),
            {
                "native_task": "CtrlAviary",
                "uses_instruction": False,
                "success_evaluator": None,
                "observation_scope": "Native drone pose, twist and motor speeds; no navigation or hover policy supplied",
            },
            actions=[f"motor.target_rpm.{i}" for i in range(4)],
            versions={
                "gym-pybullet-drones": version("gym-pybullet-drones"),
                "pybullet": version("pybullet"),
            },
        )

    def step(self, action):
        raw, reward, terminated, truncated, _ = self.env.step(self.action(action).reshape(1, 4))
        return self.result(
            raw.reshape(-1), self.images(), reward, terminated=terminated, truncated=truncated
        )

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
