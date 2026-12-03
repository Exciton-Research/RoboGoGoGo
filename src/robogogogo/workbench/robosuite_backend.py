"""robosuite adapter retaining each robot/controller's native action contract."""

import copy
from dataclasses import replace

import numpy as np

from .contracts import EEF_STATE_NAMES, EnvironmentSpec, Observation, StepResult, eef_state


class RobosuiteEnvironment:
    def __init__(self, config):
        if not config.robots:
            raise ValueError("robosuite tasks require an explicit robot list")
        reserved = {
            "env_name",
            "robots",
            "seed",
            "horizon",
            "control_freq",
            "has_renderer",
            "has_offscreen_renderer",
            "use_camera_obs",
            "use_object_obs",
            "camera_names",
            "camera_heights",
            "camera_widths",
            "ignore_done",
        }
        if reserved & config.kwargs.keys():
            raise ValueError(
                "Use task configuration fields instead of overriding backend contracts"
            )
        self.physics = None
        self.last_physics = None
        if "physics" in config.kwargs:
            from robogogogo_sdk.physics import settings

            if not config.task.startswith("PickPlace"):
                raise ValueError("The physical contact profile currently requires native PickPlace")
            config = replace(
                config, kwargs={**config.kwargs, "physics": settings(config.kwargs["physics"])}
            )
        self.state_mode = config.kwargs.get("state_mode", "proprio")
        if self.state_mode not in ("proprio", "object", "eef", "toolhang-state"):
            raise ValueError(
                "state_mode must be proprio, object, eef or the declared ToolHang state profile"
            )
        if (
            self.state_mode == "toolhang-state"
            or config.kwargs.get("policy_profile") == "diffusion-toolhang"
        ):
            from .diffusion_toolhang import validate_config

            validate_config(config)
        self.reset_mode = config.kwargs.get("reset_mode", "recreate")
        if self.reset_mode not in {"recreate", "reuse"}:
            raise ValueError("reset_mode must be recreate or reuse")
        self.config, self.env, self.steps = config, None, 0

    def _make_native(self, seed):
        import robosuite as suite

        c = self.config
        kwargs = copy.deepcopy(c.kwargs)
        kwargs.pop("state_mode", None)
        kwargs.pop("reset_mode", None)
        kwargs.pop("physics", None)
        if self.reset_mode == "reuse":
            kwargs["hard_reset"] = False
        profile = kwargs.pop("policy_profile", None)
        if profile == "diffusion-toolhang":
            if suite.__version__ != "1.4.1":
                raise ValueError(
                    "The published ToolHang policy requires its isolated robosuite 1.4.1 runtime"
                )
            controller = suite.load_controller_config(default_controller="OSC_POSE")
            controller["control_delta"] = False
            self.profile_controller = copy.deepcopy(controller)
            np.random.seed(seed)
            return suite.make(
                env_name=c.task,
                robots=list(c.robots),
                controller_configs=controller,
                horizon=c.max_steps,
                control_freq=c.control_hz,
                has_renderer=False,
                has_offscreen_renderer=bool(c.cameras),
                use_camera_obs=bool(c.cameras),
                use_object_obs=True,
                camera_names=list(c.cameras),
                camera_heights=c.camera_size[0],
                camera_widths=c.camera_size[1],
                ignore_done=False,
            )
        if profile is not None:
            if (
                profile != "libero-osc"
                or c.robots != ("Panda",)
                or c.backend != "robosuite"
                or "controller_configs" in kwargs
            ):
                raise ValueError(
                    "The experimental LIBERO OSC profile requires one fixed Panda and its declared controller"
                )
            from robosuite.controllers import load_composite_controller_config

            controller = load_composite_controller_config(controller="BASIC", robot="Panda")
            controller["body_parts"] = {"right": controller["body_parts"]["right"]}
            for part in controller["body_parts"].values():
                if part.get("type") == "OSC_POSE":
                    part.update(input_ref_frame="world", input_type="delta")
            kwargs["controller_configs"] = controller
        # The native offscreen renderer tears down the previous simulation before
        # a hard reset. mjviewer's reset path leaves an old GL context for later
        # garbage collection, which can invalidate the current camera buffers.
        kwargs.setdefault("renderer", "mujoco")
        return suite.make(
            env_name=c.task,
            robots=list(c.robots),
            seed=seed,
            horizon=c.max_steps,
            control_freq=c.control_hz,
            has_renderer=False,
            has_offscreen_renderer=bool(c.cameras),
            use_camera_obs=bool(c.cameras),
            use_object_obs=self.state_mode == "object",
            camera_names=list(c.cameras),
            camera_heights=c.camera_size[0],
            camera_widths=c.camera_size[1],
            ignore_done=False,
            **kwargs,
        )

    def reset(self, seed):
        if type(seed) is not int or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        import mujoco
        import robosuite

        c = self.config
        if self.reset_mode == "recreate" or self.env is None:
            self.close()
            self.env = self._make_native(seed)
        else:
            # Preserve native samplers referencing this generator while reseeding
            # every soft-reset episode explicitly. Robot resets use this RNG too.
            self.env.rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
        np.random.seed(seed)
        if "physics" in c.kwargs:
            if self.physics is None:
                from .physics import PickPlacePhysics

                self.physics = PickPlacePhysics(self.env, c.kwargs["physics"])
            self.physics.configure(seed)
        raw = self.env.reset()
        if self.physics is not None:
            self.physics.reset()
        self._resolve_instruction()
        c = self.config
        ratio = self.env.control_timestep / self.env.model_timestep
        if not np.isclose(ratio, round(ratio), atol=1e-8, rtol=0):
            self.close()
            raise ValueError(
                "The native physics timestep must divide the declared control interval"
            )
        self.steps = 0
        self.ended = False
        self.state_keys = tuple(
            sorted(k for k in raw if k.startswith("robot") and k.endswith("proprio-state"))
        )
        if self.state_mode == "object":
            if "object-state" not in raw:
                raise ValueError("This task does not expose native object-state observations")
            self.state_keys += ("object-state",)
        if not self.state_keys:
            raise ValueError("robosuite task did not expose robot proprioception")
        low, high = self.env.action_spec
        toolhang = self.state_mode == "toolhang-state"
        if toolhang:
            from .diffusion_toolhang import STATE_NAMES

            # Native OSC input bounds describe scaled deltas. Absolute mode
            # consumes world positions and principal axis-angle rotations directly.
            low, high = (-2, -2, -2, -np.pi, -np.pi, -np.pi, -1), (2, 2, 2, np.pi, np.pi, np.pi, 1)
        controllers = [
            copy.deepcopy(
                self.profile_controller if toolhang else robot.composite_controller_config
            )
            for robot in self.env.robots
        ]
        self.spec = EnvironmentSpec(
            config=c,
            backend_version=self._version(),
            state_names=STATE_NAMES
            if toolhang
            else tuple(f"{k}.{i}" for k in self.state_keys for i in range(raw[k].size))
            if self.state_mode in {"proprio", "object"}
            else EEF_STATE_NAMES,
            action_names=tuple(f"control_{i}" for i in range(len(low))),
            action_low=tuple(map(float, low)),
            action_high=tuple(map(float, high)),
            task_metadata={
                **self._task_metadata(),
                "state_mode": self.state_mode,
                "reset_mode": self.reset_mode,
                "privileged_state": self.state_mode == "object",
                "reward_shaping": bool(c.kwargs.get("reward_shaping", False)),
                **(
                    {
                        "state_representation": "toolhang_full_simulator_state",
                        "privileged_state": True,
                        "includes_assembly_flags": True,
                    }
                    if toolhang
                    else {}
                ),
                **(
                    {"state_representation": "eef_pos_axisangle_gripper"}
                    if self.state_mode == "eef"
                    else {}
                ),
                **(
                    {"policy_profile": self.config.kwargs["policy_profile"]}
                    if "policy_profile" in self.config.kwargs
                    else {}
                ),
            },
            action_semantics={
                "representation": "absolute_eef_world_pose"
                if toolhang
                else "robosuite native controller input",
                **(
                    {
                        "units": ["m", "m", "m", "rad", "rad", "rad", "normalized"],
                        "bounds_source": "profile workspace bounds and principal rotations; native OSC input bounds describe delta mode",
                        "reference_pose": {
                            "position": [f"robot0.eef_position.{axis}" for axis in "xyz"],
                            "quaternion": [f"robot0.eef_quaternion.{axis}" for axis in "xyzw"],
                        },
                    }
                    if toolhang
                    else {}
                ),
                "controllers": controllers,
                "ordering": "robot list order, then composite-controller part order",
            },
            camera_shapes={name: (*c.camera_size, 3) for name in c.cameras},
            runtime_versions={
                "mujoco": mujoco.__version__,
                "numpy": np.__version__,
                "robosuite": robosuite.__version__,
            },
        )
        if self.physics is not None:
            self.spec = replace(
                self.spec,
                state_names=self.spec.state_names
                + (self.physics.state_names if self.physics.settings["observations"] else ()),
                task_metadata={**self.spec.task_metadata, "physics": self.physics.descriptor()},
            )
        return self._observation(raw)

    def _task_metadata(self):
        objects = getattr(self.env, "objects", [])
        return {
            "asset_source": "robosuite native task",
            "objects": [{"name": obj.name, "type": type(obj).__name__} for obj in objects],
        }

    def _resolve_instruction(self):
        pass

    def _version(self):
        import robosuite

        return robosuite.__version__

    def _observation(self, raw):
        from robosuite import macros

        observation = Observation(
            state=np.concatenate(
                [
                    raw["object-state"],
                    raw["robot0_eef_pos"],
                    raw["robot0_eef_quat"],
                    raw["robot0_gripper_qpos"],
                ]
            ).astype(np.float32)
            if self.state_mode == "toolhang-state"
            else eef_state(raw)
            if self.state_mode == "eef"
            else np.concatenate([np.asarray(raw[k]).ravel() for k in self.state_keys]).astype(
                np.float32
            ),
            # robosuite's OpenGL convention is bottom-up; standardize to top-left RGB.
            images={
                name: np.asarray(raw[f"{name}_image"])[
                    :: (-1 if macros.IMAGE_CONVENTION == "opengl" else 1)
                ].copy()
                for name in self.config.cameras
            },
            timestamp=self.steps / self.config.control_hz,
        )
        if self.physics is not None:
            physical, self.last_physics = self.physics.sample(
                transition=self.steps > self.physics.steps
            )
            if self.physics.settings["observations"]:
                observation = replace(
                    observation, state=np.concatenate([observation.state, physical])
                )
        observation.validate(self.spec)
        return observation

    def step(self, action):
        if self.env is None or self.ended:
            raise RuntimeError("Reset the environment before stepping")
        action = self.spec.validate_action(action)
        raw, reward, done, _ = self.env.step(action)
        self.steps += 1
        success = bool(self.env._check_success())
        # robosuite's done flag is the horizon, not a task-success terminal.
        truncated = self.steps >= self.config.max_steps or bool(done)
        self.ended = success or truncated
        observation = self._observation(raw)
        from .physics import compact_packet

        return StepResult(
            observation,
            float(reward),
            success,
            truncated and not success,
            success,
            {"physics": compact_packet(self.last_physics)} if self.last_physics is not None else {},
        )

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
            self.physics = None
            self.last_physics = None
