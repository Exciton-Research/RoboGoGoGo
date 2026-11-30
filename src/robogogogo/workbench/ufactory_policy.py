"""Safely extract and serve UFACTORY's pinned DDPG reach actor (no pickle loading)."""

import argparse
import contextlib
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

CHECKPOINT_SHA256 = "b6ca6fd9acbcc89934ffbbd80e2757b1220c9300e839dcf382278c5479a2622c"


def convert_checkpoint(checkpoint, directory):
    import torch

    checkpoint, directory = Path(checkpoint), Path(directory)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("UFACTORY checkpoint checksum mismatch")
    directory.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(checkpoint) as archive, archive.open("policy.pth") as stream:
        tensors = torch.load(stream, weights_only=True, map_location="cpu")
    weights = {
        k: tensors[k].numpy()
        for i in (0, 2, 4, 6)
        for k in (f"actor.mu.{i}.weight", f"actor.mu.{i}.bias")
    }
    np.savez(directory / "actor.npz", **weights)
    (directory / "config.json").write_text(
        json.dumps(
            dict(
                type="ufactory-ddpg",
                input_order=["achieved_goal", "desired_goal", "observation"],
                source_sha256=CHECKPOINT_SHA256,
            )
        )
    )
    return directory


class ReachPolicy:
    def __init__(self, checkpoint):
        folder = Path(checkpoint)
        config = json.loads((folder / "config.json").read_text())
        if config.get("type") != "ufactory-ddpg":
            raise ValueError("Select a converted UFACTORY DDPG checkpoint")
        with np.load(folder / "actor.npz", allow_pickle=False) as archive:
            self.weights = [
                tuple(archive[f"actor.mu.{i}.{key}"].copy() for key in ("weight", "bias"))
                for i in (0, 2, 4, 6)
            ]
        expected = ((512, 12), (512, 512), (512, 512), (3, 512))
        for (weight, bias), shape in zip(self.weights, expected, strict=True):
            if (
                weight.shape != shape
                or bias.shape != (shape[0],)
                or not all(np.isfinite(value).all() for value in (weight, bias))
            ):
                raise ValueError("Invalid reach actor tensor dimensions or values")
        self.metadata = dict(
            policy_type="DDPG",
            uses_instruction=False,
            uses_numeric_goal=True,
            checkpoint_source=str(folder),
            source_sha256=config.get("source_sha256"),
            observation_scope="explicit numeric target, EEF position and velocity; no image input",
        )

    def reset(self, environment):
        from .contracts import EnvironmentSpec
        from .workflows.graph import task_config
        from .workflows.models import RECIPES, validate_pair

        spec = EnvironmentSpec.from_dict(environment)
        validate_pair(next(r for r in RECIPES if r["id"] == "ufactory-ddpg-reach"), spec.config)
        if len(spec.state_names) != 12 or len(spec.action_names) != 3:
            raise ValueError(
                "Reach actor requires the declared 12-state / 3-action native contract"
            )
        # Preserve native semantics, not just vector dimensions.
        expected = task_config({"preset": "ufactory-xarm6-reach"})
        if spec.config.kwargs != expected.kwargs:
            raise ValueError(
                "Reach actor requires achieved_goal, desired_goal, observation input order"
            )

    def act(self, request):
        value = np.asarray(request["state"], dtype=np.float32)
        if value.shape != (12,) or not np.isfinite(value).all():
            raise ValueError("Reach state must contain 12 finite values")
        for index, (weight, bias) in enumerate(self.weights):
            value = weight @ value + bias
            value = np.tanh(value) if index == 3 else np.maximum(value, 0)
        return value.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        model = ReachPolicy(args.checkpoint)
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
