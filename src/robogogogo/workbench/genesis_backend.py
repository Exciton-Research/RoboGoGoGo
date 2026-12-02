"""Genesis World native Panda physics and offscreen RGB, in an isolated worker."""

import os
import sys
from importlib.metadata import version

import numpy as np

from .native_support import NativeRecorderBoundary, flatten_state


class GenesisEnvironment(NativeRecorderBoundary):
    def __init__(self, config):
        if config.task != "PandaJointControl-v1" or config.robots != ("Panda",):
            raise ValueError("Choose the declared Genesis PandaJointControl-v1 scene")
        if set(config.kwargs) - {"device"} or config.kwargs.get("device", "cpu") not in (
            "cpu",
            "gpu",
        ):
            raise ValueError("Genesis device must be cpu or gpu")
        if config.cameras not in ((), ("scene",)):
            raise ValueError("Genesis records the native scene camera")
        self.config, self.gs, self.initialized = config, None, False

    @staticmethod
    def array(value):
        return value.detach().cpu().numpy().copy()

    def state(self):
        return flatten_state(
            {
                "joint.position": self.array(self.robot.get_dofs_position()),
                "joint.velocity": self.array(self.robot.get_dofs_velocity()),
                "cube.position": self.array(self.cube.get_pos()),
            }
        )

    def images(self):
        return {"scene": self.camera.render(rgb=True)[0]} if self.config.cameras else {}

    def reset(self, seed):
        if type(seed) is not int or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        self.close()
        if sys.platform.startswith("linux"):
            os.environ.setdefault("PYGLET_HEADLESS", "true")
            os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        print(
            "[genesis] Loading native runtime and headless renderer.", file=sys.stderr, flush=True
        )
        import genesis as gs

        self.gs = gs
        gs.init(
            backend=gs.cpu if self.config.kwargs.get("device", "cpu") == "cpu" else gs.gpu,
            seed=seed,
            logging_level="warning",
        )
        self.initialized = True
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=1 / self.config.control_hz, substeps=2),
            show_viewer=False,
        )
        self.scene.add_entity(gs.morphs.Plane())
        self.robot = self.scene.add_entity(
            gs.morphs.URDF(file="urdf/panda_bullet/panda.urdf", fixed=True)
        )
        self.cube = self.scene.add_entity(
            gs.morphs.Box(size=(0.05, 0.05, 0.05), pos=(0.55, 0, 0.025))
        )
        if self.config.cameras:
            self.camera = self.scene.add_camera(
                res=(self.config.camera_size[1], self.config.camera_size[0]),
                pos=(1.6, -1.6, 1.2),
                lookat=(0.3, 0, 0.3),
                fov=45,
                GUI=False,
            )
        print(
            "[genesis] Building native Panda physics; first kernel compilation can take several minutes.",
            file=sys.stderr,
            flush=True,
        )
        self.scene.build()
        print(
            "[genesis] Native physics built; initializing joint control and camera capture.",
            file=sys.stderr,
            flush=True,
        )
        self.robot.set_dofs_position(np.array([0, -0.5, 0, -2.2, 0, 1.7, 0.8, 0.04, 0.04]))
        self.robot.set_dofs_kp(np.array([4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100]))
        self.robot.set_dofs_kv(np.array([450, 450, 350, 350, 200, 200, 200, 10, 10]))
        low, high = self.robot.get_dofs_limit()
        low, high = self.array(low).reshape(-1), self.array(high).reshape(-1)
        state, names = self.state()
        return self.declare(
            state,
            names,
            self.images(),
            low,
            high,
            {
                "representation": "joint_position_targets",
                "units": "native joint coordinates (arm radians; fingers metres)",
                "frame": "native Panda DOF order",
                "reference_state": [[f"joint.position.{i}"] for i in range(len(low))],
                "controller": "Genesis native PD position control",
                "kp": [4500, 4500, 3500, 3500, 2000, 2000, 2000, 100, 100],
                "kv": [450, 450, 350, 350, 200, 200, 200, 10, 10],
            },
            version("genesis-world"),
            {
                "native_task": self.config.task,
                "uses_instruction": False,
                "success_evaluator": None,
                "observation_scope": "Native joint positions/velocities and simulator cube position; motion/recording scene without a task-solving policy",
                "device": self.config.kwargs.get("device", "cpu"),
            },
            actions=[f"joint.target.{i}" for i in range(len(low))],
            versions={"genesis-world": version("genesis-world"), "torch": version("torch")},
        )

    def step(self, action):
        self.robot.control_dofs_position(self.action(action))
        self.scene.step()
        state, _ = self.state()
        return self.result(state, self.images(), 0.0)

    def close(self):
        if self.initialized:
            self.gs.destroy()
            self.initialized = False
