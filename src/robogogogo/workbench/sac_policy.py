"""Load data-only native SAC actors; never loads pickled training objects."""

import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np
from robogogogo_sdk.model_releases import digest, verify
from robogogogo_sdk.online import RUNTIME, environment_contract, fingerprint, validate_definition

from .contracts import EnvironmentSpec


def spaces(definition):
    from gymnasium import spaces as gym_spaces

    spec = definition["environment_spec"]
    action = gym_spaces.Box(
        np.asarray(spec["action_low"], np.float32), np.asarray(spec["action_high"], np.float32)
    )
    if definition["observation_kind"] == "goal":
        obs = gym_spaces.Dict(
            {
                k: gym_spaces.Box(-np.inf, np.inf, shape=tuple(v), dtype=np.float32)
                for k, v in definition["goal_shapes"].items()
            }
        )
    else:
        obs = gym_spaces.Box(-np.inf, np.inf, shape=(len(spec["state_names"]),), dtype=np.float32)
    return obs, action


def normalize(observation, value):
    if not value.get("enabled"):
        return observation

    def apply(obs, key):
        rms = value["rms"][key]
        return np.clip(
            (obs - np.asarray(rms["mean"])) / np.sqrt(np.asarray(rms["var"]) + value["epsilon"]),
            -value["clip_obs"],
            value["clip_obs"],
        ).astype(np.float32)

    return (
        {k: apply(v, k) for k, v in observation.items()}
        if isinstance(observation, dict)
        else apply(observation, "state")
    )


class SACActor:
    def __init__(self, folder, *, release_sha256=None, checkpoint_sha256=None):
        from importlib.metadata import version

        import torch
        from safetensors.torch import load_file
        from stable_baselines3.common.torch_layers import CombinedExtractor, FlattenExtractor
        from stable_baselines3.sac.policies import Actor

        self.folder = Path(folder)
        if release_sha256:
            release = verify(self.folder, release_sha256)
            self.weight_sha256 = release["files"]["model.safetensors"]["sha256"]
        else:
            if checkpoint_sha256 and digest(self.folder / "checkpoint.json") != checkpoint_sha256:
                raise ValueError("Saved checkpoint receipt changed before simulation")
            receipt = json.loads((self.folder / "checkpoint.json").read_text())
            for name in (
                "model.safetensors",
                "environment.json",
                "actor.json",
                "normalization.json",
            ):
                if digest(self.folder / name) != receipt["files"][name]:
                    raise ValueError("SAC inference checkpoint changed")
            self.weight_sha256 = receipt["files"]["model.safetensors"]
        self.definition = validate_definition(
            json.loads((self.folder / "environment.json").read_text())
        )
        for package in ("torch", "stable-baselines3", "gymnasium", "numpy"):
            if version(package).split("+")[0] != RUNTIME[package]:
                raise ValueError(f"SAC execution requires {package}=={RUNTIME[package]}")
        config = json.loads((self.folder / "actor.json").read_text())
        if (
            config.get("algorithm") != "sac"
            or config.get("activation") != "relu"
            or config.get("use_sde") is not False
        ):
            raise ValueError("Unsupported native SAC actor architecture")
        architecture = config.get("net_arch")
        if (
            not isinstance(architecture, list)
            or not 1 <= len(architecture) <= 4
            or any(type(v) is not int or not 8 <= v <= 1024 for v in architecture)
        ):
            raise ValueError("Invalid SAC architecture")
        observation, action = spaces(self.definition)
        features = (
            CombinedExtractor(observation)
            if self.definition["observation_kind"] == "goal"
            else FlattenExtractor(observation)
        )
        torch.set_num_threads(1)
        self.actor = Actor(observation, action, architecture, features, features.features_dim).to(
            "cpu"
        )
        self.actor.load_state_dict(load_file(str(self.folder / "model.safetensors")), strict=True)
        self.actor.eval()
        self.normalization = json.loads((self.folder / "normalization.json").read_text())
        self.metadata = {
            "family": "SAC",
            "algorithm": "native Stable-Baselines3 SAC",
            "checkpoint_sha256": self.weight_sha256,
            "release_sha256": release_sha256,
            "execution_profile": self.definition["profile"],
            "uses_instruction": False,
            "uses_privileged_state": True,
            "state_policy": True,
            "uses_rgb": False,
            "runtime_versions": RUNTIME,
        }

    def validate_environment(self, spec):
        if any(
            name in RUNTIME and actual.split("+")[0] != RUNTIME[name]
            for name, actual in spec.runtime_versions.items()
        ):
            raise ValueError("SAC simulator runtime differs from its qualified training runtime")
        if fingerprint(environment_contract(spec.to_dict())) != self.definition["contract_sha256"]:
            raise ValueError(
                "SAC policy robot, task, state or controller differs from its training contract"
            )

    def observation(self, state):
        state = np.asarray(state, np.float32)
        if (
            state.shape != (len(self.definition["environment_spec"]["state_names"]),)
            or not np.isfinite(state).all()
        ):
            raise ValueError("SAC state does not match its native training contract")
        if self.definition["observation_kind"] == "goal":
            result, offset = {}, 0
            # The profile fixes native flat-state order. JSON object member
            # order must never change the meaning of goal coordinates.
            for key in ("observation", "achieved_goal", "desired_goal"):
                shape = self.definition["goal_shapes"][key]
                count = int(np.prod(shape))
                result[key] = state[offset : offset + count].reshape(shape)
                offset += count
            if offset != len(state):
                raise ValueError("Native goal observation layout changed")
            return result
        return state

    def predict(self, observation):
        action, _ = self.actor.predict(
            normalize(observation, self.normalization), deterministic=True
        )
        return action

    def act(self, observation, *, instruction=""):
        return self.predict(self.observation(observation.state))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--release-sha256")
    source.add_argument("--checkpoint-sha256")
    args = parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        policy = SACActor(
            args.checkpoint,
            release_sha256=args.release_sha256,
            checkpoint_sha256=args.checkpoint_sha256,
        )
    serve_policy(policy)


def serve_policy(policy):
    ready = False
    for line in sys.stdin:
        request = {}
        try:
            if len(line) > 16 * 1024 * 1024:
                raise ValueError("SAC request exceeds protocol limit")
            request = json.loads(line)
            if request["type"] == "reset":
                policy.validate_environment(EnvironmentSpec.from_dict(request["environment"]))
                if hasattr(policy, "reset_episode"):
                    policy.reset_episode(request["seed"])
                ready = True
                response = {"ready": True, "metadata": policy.metadata}
            elif request["type"] == "observation" and ready:
                response = {"action": policy.predict(policy.observation(request["state"])).tolist()}
            else:
                raise ValueError("Reset and validate the SAC environment before inference")
            response["id"] = request["id"]
        except Exception as error:
            response = {"id": request.get("id"), "error": f"{type(error).__name__}: {error}"}
        print(json.dumps(response, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
