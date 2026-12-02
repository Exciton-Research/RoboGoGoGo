"""Use a native robomimic environment definition through the shared workbench.

No checkpoint is loaded by this environment. JSON pins the native simulator,
controller and observation contract; the policy can run in another process.
"""

import copy
import hashlib
import json
from importlib import metadata
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.envs.registration import register, registry


class RobomimicEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        *,
        definition,
        definition_sha256,
        max_steps=400,
        width=256,
        height=256,
        camera="agentview",
        render_mode=None,
    ):
        path = Path(definition).expanduser()
        if path.stat().st_size > 2_000_000:
            raise ValueError("Environment definition exceeds 2 MB")
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != definition_sha256:
            raise ValueError("Environment definition changed; export the workflow again")
        self.definition = json.loads(content)
        d = self.definition
        if d.get("schema") != "robopolicy-robomimic-environment-v1":
            raise ValueError("Unsupported robomimic environment definition")
        if render_mode not in (None, "rgb_array") or type(max_steps) is not int or max_steps < 1:
            raise ValueError("Choose rgb_array rendering and a positive step budget")
        if any(type(v) is not int or not 32 <= v <= 512 for v in (width, height)):
            raise ValueError("Scene dimensions must be between 32 and 512")
        for name, version in d["runtime_versions"].items():
            if metadata.version(name) != version:
                raise ValueError(f"Environment requires {name}=={version}")
        self.shapes = d["shape_metadata"]["all_shapes"]
        modalities = d["observation_modalities"]
        if modalities.get("depth") or modalities.get("scan"):
            raise ValueError("This adapter currently supports low-dimensional and RGB policies")
        self.rgb_keys = list(modalities.get("rgb", []))
        self.state_keys = sorted(key for key in self.shapes if key not in self.rgb_keys)
        names = [
            f"{key}.{i}" for key in self.state_keys for i in range(int(np.prod(self.shapes[key])))
        ]
        if not names or len(names) > 4096:
            raise ValueError("Unsupported native state dimensions")
        self.max_steps, self.width, self.height, self.camera = max_steps, width, height, camera
        self.native = None
        self.dt = 1 / d["env_metadata"]["env_kwargs"]["control_freq"]
        dimensions = d["shape_metadata"]["ac_dim"]
        self.action_space = spaces.Box(-1.0, 1.0, (dimensions,), dtype=np.float32)
        observations = {
            "state": spaces.Box(-np.inf, np.inf, (len(names),), dtype=np.float32),
            "rgb": spaces.Box(0, 255, (height, width, 3), dtype=np.uint8),
        }
        for key in self.rgb_keys:
            shape = self.shapes[key]
            if len(shape) != 3 or shape[0] != 3:
                raise ValueError("Native RGB policy images must have CHW shapes")
            observations[key] = spaces.Box(0, 255, (shape[1], shape[2], 3), dtype=np.uint8)
        self.observation_space = spaces.Dict(observations)
        kwargs = d["env_metadata"]["env_kwargs"]
        self.workbench_spec = {
            "instruction": d["instruction"],
            "action_names": [f"native.action_{i}" for i in range(dimensions)],
            "action_semantics": {
                "representation": "robomimic_native",
                "units": "normalized",
                "control_hz": 1 / self.dt,
                "controller_configs": kwargs["controller_configs"],
            },
            "observation_names": {"state": names},
            "runtime_versions": d["runtime_versions"],
            "task_metadata": {
                "robomimic_definition_sha256": definition_sha256,
                "native_task": d["env_metadata"]["env_name"],
                "observation_scope": d["observation_scope"],
                "state_keys": self.state_keys,
                "success_criterion": "Native robomimic env.is_success()['task']",
            },
        }
        self.ended = True

    def reset(self, *, seed=None, options=None):
        from robomimic.utils import env_utils, obs_utils

        if type(seed) is not int or seed < 0 or options:
            raise ValueError("Choose a nonnegative integer seed; reset options are unsupported")
        super().reset(seed=seed)
        self.close()
        np.random.seed(seed % 2**32)
        obs_utils.initialize_obs_modality_mapping_from_dict(
            self.definition["observation_modalities"]
        )
        self.native = env_utils.create_env_from_metadata(
            copy.deepcopy(self.definition["env_metadata"]),
            render=False,
            render_offscreen=True,
            use_image_obs=bool(self.rgb_keys),
        )
        low, high = self.native.env.action_spec
        if not np.array_equal(low, self.action_space.low) or not np.array_equal(
            high, self.action_space.high
        ):
            self.close()
            raise ValueError("Native action bounds differ from this adapter's normalized contract")
        # robosuite constructs a simulator before its first hard reset. Dispose
        # of that simulator while its own context is current, before creating
        # the reset simulator. A delayed MjrContext finalizer can otherwise free
        # framebuffer IDs in the new context and corrupt later camera frames.
        native = self.native.env
        if native.hard_reset and not native.deterministic_reset:
            native.sim._render_context_offscreen.gl_ctx.make_current()
            native._destroy_sim()
        raw = self.native.reset()
        self.steps, self.ended = 0, False
        return self.observe(raw), self.info()

    def observe(self, raw):
        state = np.concatenate(
            [np.asarray(raw[key]).reshape(-1) for key in self.state_keys]
        ).astype(np.float32)
        result = {"state": state, "rgb": self.render()}
        for key in self.rgb_keys:
            pixels = np.asarray(raw[key])
            _, height, width = self.shapes[key]
            if pixels.shape != (height, width, 3) or pixels.dtype != np.uint8:
                raise ValueError("Native robomimic RGB observations must be HWC uint8")
            result[key] = pixels.copy()
        return result

    def step(self, action):
        if self.ended:
            raise RuntimeError("Reset before stepping a completed episode")
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action) or not np.isfinite(action).all():
            raise ValueError("Actions must match the finite native normalized control vector")
        raw, reward, done, _ = self.native.step(action)
        self.steps += 1
        info = self.info()
        terminated = bool(done) or info["success"]
        truncated = self.steps >= self.max_steps and not terminated
        self.ended = terminated or truncated
        return self.observe(raw), float(reward), terminated, truncated, info

    def info(self):
        return {"success": bool(self.native.is_success()["task"])}

    def render(self):
        # robosuite 1.5.1 binds its context only when it is created. Cleanup
        # of an older reset context can unbind it later, leaving readPixels
        # to return uninitialized memory. Restore this simulator's context.
        context = self.native.env.sim._render_context_offscreen
        context.gl_ctx.make_current()
        return self.native.render(
            mode="rgb_array", height=self.height, width=self.width, camera_name=self.camera
        ).copy()

    def close(self):
        if self.native is not None:
            sim = self.native.env.sim
            context = getattr(sim, "_render_context_offscreen", None)
            if context is not None:
                context.gl_ctx.make_current()
            self.native.env.close()
            self.native = None


if "RoboGoGoGoRobomimic-v0" not in registry:
    register(
        id="RoboGoGoGoRobomimic-v0", entry_point="robogogogo.environments.robomimic:RobomimicEnv"
    )
