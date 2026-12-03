"""Verified data-only TD-MPC2 world models and native latent MPC execution."""

import argparse
import contextlib
import json
import sys
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from robogogogo_sdk.model_based import PROFILE, RUNTIME, model_config, validate_definition
from robogogogo_sdk.model_releases import digest, verify

from .sac_policy import SACActor


class AgentPolicy:
    def __init__(self, agent, definition):
        self.agent, self.definition = agent, definition
        self.first = True

    def reset_episode(self, seed):
        import torch

        torch.manual_seed(seed)
        self.first = True

    def predict(self, observation, deterministic=True):
        import torch

        raw = self.agent.act(
            torch.as_tensor(observation, dtype=torch.float32),
            t0=self.first,
            eval_mode=deterministic,
        )
        self.first = False
        spec = self.definition["environment_spec"]
        low, high = np.array(spec["action_low"]), np.array(spec["action_high"])
        action = low + (raw.numpy() + 1.0) * 0.5 * (high - low)
        return np.clip(action, low, high).astype(np.float32), None


def create_agent(request, definition):
    import torch

    from .._vendor.tdmpc2.tdmpc2 import TDMPC2

    torch.set_num_threads(request["threads"])
    cfg = model_config(
        request,
        len(definition["environment_spec"]["state_names"]),
        len(definition["environment_spec"]["action_names"]),
    )
    return TDMPC2(SimpleNamespace(**cfg))


def model_tensors(agent):
    import torch

    return {
        key: value.detach().cpu().contiguous().clone()
        for key, value in agent.model.state_dict().items()
        if isinstance(value, torch.Tensor)
    }


def load_model_tensors(agent, tensors):
    import torch

    # TensorDict includes derived torch.Size/device metadata in state_dict.
    # Recreate those from the trusted bounded architecture; serialize tensors only.
    native = agent.model.state_dict()
    expected = {key for key, value in native.items() if isinstance(value, torch.Tensor)}
    if set(tensors) != expected:
        raise ValueError("TD-MPC2 tensor inventory differs from its native architecture")
    native.update(tensors)
    agent.model.load_state_dict(native, strict=True)


class ModelBasedActor(SACActor):
    def __init__(self, folder, *, release_sha256=None, checkpoint_sha256=None):
        from safetensors.torch import load_file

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
                    raise ValueError("TD-MPC2 inference files changed")
            self.weight_sha256 = receipt["files"]["model.safetensors"]
        self.definition = validate_definition(
            json.loads((self.folder / "environment.json").read_text())
        )
        for name, expected in RUNTIME.items():
            if version(name).split("+")[0] != expected:
                raise ValueError(f"TD-MPC2 requires {name}=={expected}")
        descriptor = json.loads((self.folder / "actor.json").read_text())
        if descriptor.get("algorithm") != "tdmpc2" or descriptor.get("profile") != PROFILE:
            raise ValueError("Unsupported world-model architecture")
        request = descriptor["request"]
        cfg = model_config(
            request,
            len(self.definition["environment_spec"]["state_names"]),
            len(self.definition["environment_spec"]["action_names"]),
        )
        if descriptor.get("model_config") != cfg:
            raise ValueError("TD-MPC2 architecture/configuration changed")
        self.agent = create_agent(request, self.definition)
        load_model_tensors(self.agent, load_file(str(self.folder / "model.safetensors")))
        self.agent.model.eval()
        self.controller = AgentPolicy(self.agent, self.definition)
        self.metadata = {
            "family": "TD-MPC2",
            "algorithm": "Native TD-MPC2 with latent trajectory planning",
            "checkpoint_sha256": self.weight_sha256,
            "release_sha256": release_sha256,
            "execution_profile": PROFILE,
            "uses_instruction": False,
            "uses_privileged_state": True,
            "state_policy": True,
            "uses_rgb": False,
            "runtime_versions": RUNTIME,
            "planning_horizon": request["planner"]["horizon"],
            "planning_samples": request["planner"]["samples"],
        }

    def reset_episode(self, seed):
        self.controller.reset_episode(seed)

    def predict(self, observation):
        return self.controller.predict(observation)[0]


def main():
    from .sac_policy import serve_policy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--release-sha256")
    source.add_argument("--checkpoint-sha256")
    args = parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        policy = ModelBasedActor(
            args.checkpoint,
            release_sha256=args.release_sha256,
            checkpoint_sha256=args.checkpoint_sha256,
        )
    serve_policy(policy)


if __name__ == "__main__":
    main()
