"""Pinned RL Zoo TQC actors evaluated with declared Panda-Gym v3 contracts."""

import argparse
import contextlib
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ARCHITECTURE = "sb3-panda-tqc"
RUNTIME = "sb3-panda"
STATE_KEYS = ("achieved_goal", "desired_goal", "observation")
PROFILES = {
    "Push": {
        "id": "sb3-panda-push",
        "revision": "f8752b455835270765c0f7b7d8a9d07d854b416e",
        "sha256": "66003eb97bd9ec553d0e8fab5ca4c6f785fc3e4cbd7ad72ec1f754bdfb9b818d",
        "observation_dim": 19,
        "action_dim": 3,
        "instruction": "Push the cube to the sampled numeric target.",
    },
    "PickAndPlace": {
        "id": "sb3-panda-pick-place",
        "revision": "b1c430a05d0e9c229028f0bcd2f7a8abd0986315",
        "sha256": "d51ebe1503d44ac39b7c5dd916d1d9b257e561d4bfcabae119a2c011bda8f99a",
        "observation_dim": 20,
        "action_dim": 4,
        "instruction": "Move the cube to the sampled numeric target, lifting it when required.",
    },
}
VERSIONS = {
    "panda-gym": "3.0.7",
    "pybullet": "3.2.7",
    "gymnasium": "1.2.3",
    "stable-baselines3": "2.7.0",
    "sb3-contrib": "2.7.0",
}


def native_task(task):
    return f"robogogogo.environments.sb3_panda:RoboGoGoGoPanda{task}-v0"


def state_names(task):
    robot = tuple(f"robot.eef.{kind}.{axis}" for kind in ("position", "velocity") for axis in "xyz")
    if task == "PickAndPlace":
        robot += ("robot.gripper.width",)
    objects = tuple(
        f"object.{kind}.{axis}"
        for kind in ("position", "euler", "linear_velocity", "angular_velocity")
        for axis in "xyz"
    )
    return {
        "achieved_goal": tuple(f"goal.achieved.{axis}" for axis in "xyz"),
        "desired_goal": tuple(f"goal.target.{axis}" for axis in "xyz"),
        "observation": robot + objects + ("episode.time_remaining",),
    }


def action_semantics(task):
    return {
        "representation": "panda_gym_delta_ee",
        "units": "normalized",
        "frame": "world",
        "displacement_scale_m": 0.05,
        "gripper_width_scale_m": 0.2 if task == "PickAndPlace" else 0.0,
        "controller": "Panda-Gym inverse kinematics",
        "orientation": "fixed [1,0,0,0]",
    }


def validate_config(config, task):
    if task not in PROFILES:
        raise ValueError("Choose a supported RL Zoo Panda task")
    kwargs = config.kwargs
    if (
        config.backend != "gymnasium"
        or config.task != native_task(task)
        or config.robots != ("Panda",)
        or config.control_hz != 25
        or config.cameras
        or tuple(kwargs.get("state_keys", ())) != STATE_KEYS
        or kwargs.get("render_camera") != "scene"
        or kwargs.get("render_mode") != "rgb_array"
        or kwargs.get("success_key") != "is_success"
        or set(kwargs)
        != {
            "state_keys",
            "render_camera",
            "render_mode",
            "render_width",
            "render_height",
            "success_key",
        }
        or config.camera_size != (kwargs.get("render_height"), kwargs.get("render_width"))
    ):
        raise ValueError(
            f"RL Zoo {task} requires its Panda, 25 Hz native numeric-goal/time-feature contract"
        )


def convert_checkpoint(checkpoint, directory, task):
    profile = PROFILES[task]
    checkpoint, directory = Path(checkpoint), Path(directory)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != profile["sha256"]:
        raise ValueError("RL Zoo policy tensor checksum mismatch")
    import torch
    from safetensors.torch import save_file

    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    tensors = {
        key.removeprefix("actor."): value.detach().cpu().contiguous().clone()
        for key, value in payload.items()
        if key.startswith("actor.")
    }
    if not tensors or not all(torch.isfinite(value).all() for value in tensors.values()):
        raise ValueError("RL Zoo actor tensors must be finite")
    directory.mkdir(parents=True, exist_ok=True)
    pending = directory / "actor.safetensors.pending"
    save_file(tensors, pending)
    pending.replace(directory / "actor.safetensors")
    config = {
        "type": ARCHITECTURE,
        "task": task,
        "source_repository": f"sb3/tqc-Panda{task}-v1",
        "source_revision": profile["revision"],
        "source_sha256": profile["sha256"],
        "actor_sha256": hashlib.sha256((directory / "actor.safetensors").read_bytes()).hexdigest(),
        "observation_shapes": {
            "achieved_goal": [3],
            "desired_goal": [3],
            "observation": [profile["observation_dim"]],
        },
        "action_dim": profile["action_dim"],
        "net_arch": [512, 512, 512],
        "use_sde": False,
        "observation_normalization": False,
        "training_environment": f"Panda{task}-v1",
        "execution_environment": f"Panda{task}-v3",
    }
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return directory


class PandaPolicy:
    def __init__(self, checkpoint):
        import gymnasium as gym
        import torch
        from safetensors.torch import load_file
        from sb3_contrib.tqc.policies import Actor
        from stable_baselines3.common.torch_layers import CombinedExtractor

        folder = Path(checkpoint)
        config = json.loads((folder / "config.json").read_text())
        task = config.get("task")
        if task not in PROFILES or config.get("type") != ARCHITECTURE:
            raise ValueError("Select a converted RL Zoo Panda policy")
        profile = PROFILES[task]
        if (
            config.get("source_sha256") != profile["sha256"]
            or config.get("source_revision") != profile["revision"]
        ):
            raise ValueError("RL Zoo source identity does not match this profile")
        if hashlib.sha256((folder / "actor.safetensors").read_bytes()).hexdigest() != config.get(
            "actor_sha256"
        ):
            raise ValueError("RL Zoo actor changed after conversion")
        shapes = {"achieved_goal": 3, "desired_goal": 3, "observation": profile["observation_dim"]}
        self.observation_space = gym.spaces.Dict(
            {
                key: gym.spaces.Box(-np.inf, np.inf, (size,), dtype=np.float32)
                for key, size in shapes.items()
            }
        )
        features = CombinedExtractor(self.observation_space)
        self.actor = Actor(
            self.observation_space,
            gym.spaces.Box(-1.0, 1.0, (profile["action_dim"],), dtype=np.float32),
            net_arch=[512, 512, 512],
            features_extractor=features,
            features_dim=features.features_dim,
            use_sde=False,
        )
        self.actor.load_state_dict(load_file(folder / "actor.safetensors"), strict=True)
        self.actor.set_training_mode(False)
        self.torch, self.task, self.shapes = torch, task, shapes
        torch.set_num_threads(2)
        self.ready = False
        self.metadata = {
            "family": "RL Zoo TQC",
            "uses_instruction": False,
            "uses_numeric_goal": True,
            "state_policy": True,
            "privileged_state": True,
            "observation_scope": "EEF/gripper state, object pose/velocity, numeric goal and time feature; no image input.",
            "source_repository": config["source_repository"],
            "source_revision": profile["revision"],
            "source_checkpoint_sha256": profile["sha256"],
            "actor_sha256": config["actor_sha256"],
            "training_environment": config["training_environment"],
            "execution_environment": config["execution_environment"],
            "device": "cpu",
            "native_episode_limit": 50,
        }

    def reset(self, environment):
        from .contracts import EnvironmentSpec

        spec = EnvironmentSpec.from_dict(environment)
        validate_config(spec.config, self.task)
        names = state_names(self.task)
        expected = tuple(name for key in STATE_KEYS for name in names[key])
        if (
            spec.state_names != expected
            or spec.action_semantics != action_semantics(self.task)
            or spec.task_metadata.get("time_feature_horizon") != 50
            or len(spec.action_names) != PROFILES[self.task]["action_dim"]
            or tuple(spec.action_low) != (-1.0,) * len(spec.action_names)
            or tuple(spec.action_high) != (1.0,) * len(spec.action_names)
            or any(spec.runtime_versions.get(key) != value for key, value in VERSIONS.items())
        ):
            raise ValueError(
                "RL Zoo policy requires its declared native robot, state ordering and runtime versions"
            )
        self.spec, self.ready = spec, True

    def act(self, request):
        if not self.ready:
            raise RuntimeError("Reset the RL Zoo policy with its environment contract first")
        state = np.asarray(request["state"], dtype=np.float32)
        if state.shape != (sum(self.shapes.values()),) or not np.isfinite(state).all():
            raise ValueError("RL Zoo policy state does not match the declared feature contract")
        offset, observations = 0, {}
        for key in STATE_KEYS:
            size = self.shapes[key]
            observations[key] = state[offset : offset + size]
            offset += size
        with self.torch.inference_mode():
            action, _ = self.actor.predict(observations, deterministic=True)
        return self.spec.validate_action(action).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        model = PandaPolicy(args.checkpoint)
    for line in sys.stdin:
        request = json.loads(line)
        try:
            with contextlib.redirect_stdout(sys.stderr):
                if request["type"] == "reset":
                    model.reset(request["environment"])
                    response = dict(id=request["id"], ready=True, metadata=model.metadata)
                elif request["type"] == "observation":
                    response = dict(id=request["id"], action=model.act(request))
                else:
                    raise ValueError("Unknown model request")
        except Exception as error:
            response = dict(id=request["id"], error=f"{type(error).__name__}: {error}")
        print(json.dumps(response, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
