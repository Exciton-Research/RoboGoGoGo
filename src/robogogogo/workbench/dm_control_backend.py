"""Native DeepMind Control Suite tasks, actions, rewards and RGB cameras."""

from importlib.metadata import version

import numpy as np

from .native_support import NativeRecorderBoundary, flatten_state


class DMControlEnvironment(NativeRecorderBoundary):
    def __init__(self, config):
        if set(config.kwargs) - {"camera_ids"}:
            raise ValueError("dm-control accepts camera_ids; task and timing remain native")
        self.config, self.env = config, None

    def images(self):
        cameras = self.config.kwargs.get("camera_ids", {})
        return {
            name: self.env.physics.render(*self.config.camera_size, camera_id=cameras.get(name, 0))
            for name in self.config.cameras
        }

    def reset(self, seed):
        from dm_control import suite

        if type(seed) is not int or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        self.close()
        parts = self.config.task.split("/")
        if len(parts) != 2 or tuple(parts) not in suite.ALL_TASKS:
            raise ValueError("Choose a native dm_control domain/task")
        self.env = suite.load(*parts, task_kwargs={"random": seed})
        if not np.isclose(self.env.control_timestep(), 1 / self.config.control_hz):
            self.close()
            raise ValueError("control_hz must match the selected native dm_control task timestep")
        time_step = self.env.reset()
        state, names = flatten_state(time_step.observation)
        action = self.env.action_spec()
        return self.declare(
            state,
            names,
            self.images(),
            action.minimum,
            action.maximum,
            {
                "representation": "dm_control_native_actuators",
                "units": "native actuator controls",
                "frame": "native model actuator order",
                "actuator_names": [
                    self.env.physics.model.id2name(i, "actuator") or f"actuator_{i}"
                    for i in range(action.shape[0])
                ],
            },
            version("dm-control"),
            {
                "native_task": self.config.task,
                "uses_instruction": False,
                "observation_scope": "Native task observation dictionary, including task-defined goal/object features",
                "success_evaluator": None,
                "reward_scope": "Native task reward; reward is not an independent success label",
            },
            versions={"dm-control": version("dm-control"), "mujoco": version("mujoco")},
        )

    def step(self, action):
        value = self.env.step(self.action(action))
        state, _ = flatten_state(value.observation)
        terminal = value.last() and value.discount == 0
        return self.result(
            state,
            self.images(),
            value.reward or 0.0,
            terminated=terminal,
            truncated=value.last() and not terminal,
        )

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
