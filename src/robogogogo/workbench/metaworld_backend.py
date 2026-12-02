"""Native MetaWorld V3 Sawyer tasks with seeded MT1 task sampling."""

from importlib.metadata import version

import numpy as np

from .native_support import NativeRecorderBoundary


class MetaWorldEnvironment(NativeRecorderBoundary):
    def __init__(self, config):
        if config.robots != ("Sawyer",) or set(config.kwargs) - {"camera_name", "task_index"}:
            raise ValueError("MetaWorld uses its native Sawyer; choose camera_name and task_index")
        if len(config.cameras) > 1:
            raise ValueError("This MetaWorld adapter records one native render camera")
        self.config, self.env = config, None

    def images(self):
        return {name: self.env.render() for name in self.config.cameras}

    def reset(self, seed):
        import metaworld

        if type(seed) is not int or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        self.close()
        benchmark = metaworld.MT1(self.config.task, seed=seed)
        index = self.config.kwargs.get("task_index", seed % len(benchmark.train_tasks))
        if type(index) is not int or not 0 <= index < len(benchmark.train_tasks):
            raise ValueError("Choose a valid native MT1 task_index")
        self.env = benchmark.train_classes[self.config.task](
            render_mode="rgb_array",
            camera_name=self.config.kwargs.get("camera_name", "corner2"),
            height=self.config.camera_size[0],
            width=self.config.camera_size[1],
        )
        self.env.set_task(benchmark.train_tasks[index])
        state, _ = self.env.reset(seed=seed)
        if not np.isclose(self.env.dt, 1 / self.config.control_hz):
            self.close()
            raise ValueError("control_hz must match native MetaWorld dt")
        return self.declare(
            state,
            [f"native_observation.{i}" for i in range(len(state))],
            self.images(),
            self.env.action_space.low,
            self.env.action_space.high,
            {
                "representation": "metaworld_native_xyz_gripper",
                "frame": "world",
                "units": "normalized",
                "displacement_scale_m": 0.01,
                "gripper": "Native opposing finger controls",
            },
            version("metaworld"),
            {
                "native_task": self.config.task,
                "task_index": index,
                "benchmark": "MT1 training task distribution",
                "uses_instruction": False,
                "observation_scope": "Native goal-observable state, including object poses and target",
                "success_evaluator": "Native info.success",
            },
            actions=["eef.delta_x", "eef.delta_y", "eef.delta_z", "gripper.command"],
            versions={"metaworld": version("metaworld"), "mujoco": version("mujoco")},
        )

    def step(self, action):
        state, reward, terminated, truncated, info = self.env.step(
            self.action(action).astype(np.float32)
        )
        value = info.get("success")
        if value is not None and value not in (0, 1, False, True):
            raise ValueError("MetaWorld returned an invalid native success flag")
        return self.result(
            state,
            self.images(),
            reward,
            terminated=terminated,
            truncated=truncated,
            success=None if value is None else bool(value),
        )

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
