"""Pinned MuJoCo Playground/REAF tasks on native MuJoCo CPU physics."""

from importlib.metadata import version

import numpy as np

from .native_support import NativeRecorderBoundary, flatten_state

PLAYGROUND_TASKS = {
    "SO101PickCube": "SO101",
    "TrossenPickCube": "WidowX AI",
    "CartpoleBalance": "Cartpole",
    "CartpoleSwingUp": "Cartpole",
}


class PlaygroundEnvironment(NativeRecorderBoundary):
    def __init__(self, config):
        if config.task not in PLAYGROUND_TASKS or config.robots != (PLAYGROUND_TASKS[config.task],):
            raise ValueError("Choose a supported Playground task with its native robot")
        if set(config.kwargs) - {"action_limit", "camera_id"} or config.cameras not in (
            (),
            ("scene",),
        ):
            raise ValueError("Playground accepts action_limit and camera_id; camera is scene")
        self.limit = config.kwargs.get("action_limit", 1.0)
        if (
            isinstance(self.limit, bool)
            or not isinstance(self.limit, (int, float))
            or not np.isfinite(self.limit)
            or not 0 < self.limit <= 100
        ):
            raise ValueError("Choose a finite positive Playground action_limit up to 100")
        self.config, self.env, self.renderer = config, None, None

    def state(self, timestep):
        # Use the native policy observation only; critic features stay outside policy input.
        return flatten_state({"policy": timestep.observation["policy"].detach().cpu().numpy()})

    def images(self):
        if self.renderer is None:
            return {}
        self.renderer.update_scene(
            self.env.device_layer.sim.mj_data, camera=self.config.kwargs.get("camera_id", 0)
        )
        return {"scene": self.renderer.render()}

    def reset(self, seed):
        import mujoco
        import torch
        from mujoco_playground._src.rl import env_registry, rng
        from reaf.simulation.torch import environment as native_environment

        if type(seed) is not int or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        self.close()
        torch.set_num_threads(2)
        rng.seed(seed)
        self.env = env_registry.get(self.config.task).env_builder(
            nworld=1, device="cpu", impl="cpp"
        )
        self.env.auto_reset_mode = native_environment.AutoResetMode.DISABLED
        if not np.isclose(self.env.device_layer.control_timestep, 1 / self.config.control_hz):
            raise ValueError("control_hz must match the native Playground task timestep")
        self.action_specs = self.env.action_spec()
        self.widths = {key: int(np.prod(spec.shape[1:])) for key, spec in self.action_specs.items()}
        if self.config.cameras:
            self.renderer = mujoco.Renderer(
                self.env.device_layer.sim.mj_model,
                height=self.config.camera_size[0],
                width=self.config.camera_size[1],
            )
        timestep = self.env.reset()
        state, names = self.state(timestep)
        count = sum(self.widths.values())
        return self.declare(
            state,
            names,
            self.images(),
            [-self.limit] * count,
            [self.limit] * count,
            {
                "representation": "playground_native_task_actions",
                "units": "native task action coordinates",
                "frame": "native action-spec dictionary order",
                "action_keys": list(self.widths),
                "action_envelope": [-self.limit, self.limit],
                "native_action_bounds": "Native Array is unbounded; this adapter explicitly limits accepted actions without clipping",
                "controller": "Pinned task's native command processors and actuator scaling",
            },
            version("playground"),
            {
                "native_task": self.config.task,
                "uses_instruction": False,
                "success_evaluator": None,
                "observation_scope": "Native policy observations; critic observations excluded",
                "physics_impl": "REAF cpp / MuJoCo CPU, one world, automatic reset disabled",
                "reward_scope": "Native reward; no success inferred from reward terms",
            },
            actions=[f"{key}.{i}" for key, width in self.widths.items() for i in range(width)],
            versions={
                "playground": version("playground"),
                "reaf-sim": version("reaf-sim"),
                "mujoco": version("mujoco"),
                "mujoco-warp": version("mujoco-warp"),
            },
        )

    def step(self, action):
        import torch

        vector = self.action(action)
        commands = {}
        offset = 0
        for key, width in self.widths.items():
            commands[key] = torch.tensor(
                vector[offset : offset + width], dtype=torch.float32
            ).reshape(self.action_specs[key].shape)
            offset += width
        value = self.env.step(commands)
        state, _ = self.state(value)
        reward = value.reward["reward"] if isinstance(value.reward, dict) else value.reward
        ended = bool(value.last().item())
        discount = value.discount
        terminal = (
            ended
            and discount is not None
            and not isinstance(discount, dict)
            and float(discount.item()) == 0
        )
        return self.result(
            state,
            self.images(),
            float(reward.item()),
            terminated=terminal,
            truncated=ended and not terminal,
        )

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        if self.env is not None:
            self.env.close()
            self.env = None
