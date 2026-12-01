"""LIBERO suites, official initial states and native OSC actions (isolated runtime)."""

import copy
import hashlib
import os
import tempfile
from dataclasses import replace
from importlib import metadata, util
from pathlib import Path

import numpy as np

from .contracts import EEF_STATE_NAMES, EnvironmentSpec, Observation, StepResult, eef_state

LIBERO_ASSET_GROUPS = ("scenes", "stable_hope_objects", "articulated_objects")


def libero_assets_ready(root):
    root = Path(root)
    return all(
        (root / name).is_dir() and any((root / name).iterdir()) for name in LIBERO_ASSET_GROUPS
    )


def prepare_libero():
    """Resolve one asset location and repair relocated app-owned configurations."""
    import yaml

    root = Path(next(iter(util.find_spec("libero").submodule_search_locations))) / "libero"
    explicit_config = "LIBERO_CONFIG_PATH" in os.environ
    config = Path(os.environ.get("LIBERO_CONFIG_PATH", "runs/workbench/libero-config")).resolve()
    default_assets = Path("runs/workbench/libero-assets").resolve()
    config.mkdir(parents=True, exist_ok=True)
    path = config / "config.yaml"
    original = path.read_bytes() if path.exists() else None
    defaults = dict(
        benchmark_root=str(root),
        bddl_files=str(root / "bddl_files"),
        init_states=str(root / "init_files"),
        datasets=str(config / "datasets"),
        assets=str(default_assets),
        robogogogo_managed=True,
    )
    values = yaml.safe_load(original) if original is not None else dict(defaults)
    if not isinstance(values, dict):
        raise ValueError(f"Invalid LIBERO configuration: {path}")
    managed = (
        original is None
        or not explicit_config
        or values.get("robogogogo_managed") is True
        or os.environ.get("ROBOGOGOGO_MANAGED_LIBERO_CONFIG") == "1"
    )
    assets = (
        Path(os.environ.get("ROBOGOGOGO_LIBERO_ASSETS", values.get("assets", str(default_assets))))
        .expanduser()
        .resolve()
    )
    if managed:
        if "ROBOGOGOGO_LIBERO_ASSETS" not in os.environ and (
            not assets.is_dir()
            or (not libero_assets_ready(assets) and libero_assets_ready(default_assets))
        ):
            assets = default_assets
        for key in ("benchmark_root", "bddl_files", "init_states", "datasets"):
            current = values.get(key)
            if not isinstance(current, str) or not Path(current).expanduser().is_dir():
                values[key] = defaults[key]
        values.update(assets=str(assets), robogogogo_managed=True)
    changed = original is None or yaml.safe_load(original) != values
    if changed:
        if original is not None:
            backup = path.with_name(
                "config.yaml.before-relocation-" + hashlib.sha256(original).hexdigest()[:12]
            )
            try:
                with backup.open("xb") as stream:
                    stream.write(original)
            except FileExistsError:
                pass
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", dir=config, prefix=".config-", delete=False
            ) as stream:
                temporary = Path(stream.name)
                yaml.safe_dump(values, stream)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    # Preparation, explicit downloads and reset must use this exact directory.
    os.environ["LIBERO_CONFIG_PATH"] = str(config)
    os.environ["ROBOGOGOGO_LIBERO_ASSETS"] = str(assets)
    import libero.libero as libero

    if Path(libero.config_file).resolve() != path:
        raise ValueError("LIBERO was already imported with a different configuration directory")
    if assets.is_dir():
        libero._assets_path_cache = str(assets)
    return libero


def catalog():
    prepare_libero()
    from libero.libero import benchmark

    return {
        "version": metadata.version("hf-libero"),
        "robots": ["Panda"],
        "tasks": [
            dict(task=f"{name}/{i}", instruction=suite.get_task(i).language)
            for name, factory in sorted(benchmark.get_benchmark_dict().items())
            if name in benchmark.task_maps
            for suite in [factory(task_order_index=0)]
            for i in range(suite.n_tasks)
        ],
        "note": "LIBERO benchmark fixes the robot; other backends support other embodiments.",
    }


class LiberoEnvironment:
    def __init__(self, config):
        if config.robots != ("Panda",):
            raise ValueError("Native LIBERO suites require robots=['Panda']")
        reserved = {
            "robots",
            "bddl_file_name",
            "control_freq",
            "horizon",
            "camera_names",
            "camera_heights",
            "camera_widths",
            "use_camera_obs",
            "has_renderer",
            "has_offscreen_renderer",
            "ignore_done",
        }
        if reserved & config.kwargs.keys():
            raise ValueError("Use task fields instead of overriding LIBERO contracts")
        self.config, self.env, self.steps = config, None, 0
        self.terminate_on_success = True

    def reset(self, seed):
        if type(seed) is not int or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        prepare_libero()
        assets = Path(os.environ["ROBOGOGOGO_LIBERO_ASSETS"])
        if not libero_assets_ready(assets):
            raise FileNotFoundError(
                f"Missing or incomplete LIBERO assets at {assets}; automatic asset preparation must finish before simulation"
            )
        import mujoco
        import robosuite
        from libero.libero import benchmark
        from libero.libero.envs.env_wrapper import ControlEnv

        self.close()
        suite_name, index = self.config.task.split("/")
        suite = benchmark.get_benchmark_dict()[suite_name](task_order_index=0)
        index = int(index)
        if not 0 <= index < suite.n_tasks:
            raise ValueError("LIBERO task index out of range")
        task = suite.get_task(index)
        self.config = replace(self.config, instruction=task.language)
        c = self.config
        kwargs = copy.deepcopy(c.kwargs)
        self.state_mode = kwargs.pop("state_mode", "proprio")
        if self.state_mode not in ("proprio", "eef"):
            raise ValueError("LIBERO state_mode must be proprio or eef")
        states = suite.get_task_init_states(index)
        initial_index = kwargs.pop("init_state_index", seed % len(states))
        settle = kwargs.pop("settle_steps", 10)
        settle_action = kwargs.pop("settle_action", None)
        if type(initial_index) is not int or not 0 <= initial_index < len(states):
            raise ValueError("Invalid LIBERO initial state index")
        if type(settle) is not int or not 0 <= settle <= 100:
            raise ValueError("LIBERO settle_steps must be between 0 and 100")
        # robosuite 1.4's samplers use the legacy global numpy RNG.
        np.random.seed(seed)
        self.env = ControlEnv(
            bddl_file_name=suite.get_task_bddl_file_path(index),
            robots=list(c.robots),
            control_freq=c.control_hz,
            horizon=c.max_steps + settle,
            has_renderer=False,
            has_offscreen_renderer=bool(c.cameras),
            use_camera_obs=bool(c.cameras),
            camera_names=list(c.cameras),
            camera_heights=c.camera_size[0],
            camera_widths=c.camera_size[1],
            ignore_done=False,
            **kwargs,
        )
        self.env.seed(seed)
        # Bypass ControlEnv.reset's unbounded upstream retry loop.
        self.env.env.reset()
        raw = self.env.set_init_state(np.asarray(states[initial_index]))
        low, high = self.env.env.action_spec
        initial_action = (
            np.zeros_like(low) if settle_action is None else np.asarray(settle_action, dtype=float)
        )
        if (
            initial_action.shape != low.shape
            or not np.isfinite(initial_action).all()
            or (initial_action < low).any()
            or (initial_action > high).any()
        ):
            raise ValueError("LIBERO settle_action must match the native action space")
        for _ in range(settle):
            raw, _, _, _ = self.env.step(initial_action)
        self.steps, self.ended = 0, False
        self.terminate_on_success = True
        ratio = self.env.env.control_timestep / self.env.env.model_timestep
        if not np.isclose(ratio, round(ratio), atol=1e-8, rtol=0):
            raise ValueError("LIBERO native physics timestep must divide control interval")
        self.state_keys = tuple(
            sorted(k for k in raw if k.startswith("robot") and k.endswith("proprio-state"))
        )
        if not self.state_keys:
            raise ValueError("LIBERO did not expose robot proprioception")
        self.spec = EnvironmentSpec(
            config=c,
            backend_version=metadata.version("hf-libero"),
            state_names=tuple(f"{k}.{i}" for k in self.state_keys for i in range(raw[k].size))
            if self.state_mode == "proprio"
            else EEF_STATE_NAMES,
            action_names=tuple(f"control_{i}" for i in range(len(low))),
            action_low=tuple(map(float, low)),
            action_high=tuple(map(float, high)),
            action_semantics={
                "representation": "LIBERO native robosuite OSC controller input",
                "controllers": [
                    robosuite.load_controller_config(
                        default_controller=c.kwargs.get("controller", "OSC_POSE")
                    )
                ],
            },
            task_metadata={
                "state_representation": "eef_pos_axisangle_gripper"
                if self.state_mode == "eef"
                else "native_proprioception",
                "suite": suite_name,
                "task_index": index,
                "initial_state_index": initial_index,
                "settle_steps": settle,
                "settle_action": initial_action.tolist(),
            },
            camera_shapes={name: (*c.camera_size, 3) for name in c.cameras},
            runtime_versions={
                "mujoco": mujoco.__version__,
                "robosuite": robosuite.__version__,
                "numpy": np.__version__,
            },
        )
        return self._observation(raw)

    def configure_episode_goal(self, instruction):
        """Keep unrelated native success from ending a custom-instruction trial."""
        from .evaluation import evaluation_scope

        self.terminate_on_success = evaluation_scope(
            instruction=instruction, native_instruction=self.spec.config.instruction
        )["instruction_matches_native_task"]
        self.spec = replace(
            self.spec,
            task_metadata={
                **self.spec.task_metadata,
                "terminate_on_native_success": self.terminate_on_success,
            },
        )

    def _observation(self, raw):
        from robosuite import macros

        if self.state_mode == "eef":
            state = eef_state(raw)
        else:
            state = np.concatenate([np.asarray(raw[k]).ravel() for k in self.state_keys]).astype(
                np.float32
            )
        obs = Observation(
            state,
            {
                name: np.asarray(raw[f"{name}_image"])[
                    :: -1 if macros.IMAGE_CONVENTION == "opengl" else 1
                ].copy()
                for name in self.config.cameras
            },
            self.steps / self.config.control_hz,
        )
        obs.validate(self.spec)
        return obs

    def step(self, action):
        if self.env is None or self.ended:
            raise RuntimeError("Reset the environment before stepping")
        action = self.spec.validate_action(action)
        raw, reward, done, _ = self.env.step(action)
        self.steps += 1
        success = bool(self.env.check_success())
        # Upstream LIBERO returns done=True when its original BDDL goal is met.
        # That event remains recorded, but cannot end an unrelated user goal.
        terminated = success and self.terminate_on_success
        truncated = (bool(done) and not success) or self.steps >= self.config.max_steps
        self.ended = terminated or truncated
        return StepResult(
            self._observation(raw), float(reward), terminated, truncated and not terminated, success
        )

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
