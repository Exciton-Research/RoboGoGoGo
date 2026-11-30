"""Serve a compatible LeRobot checkpoint over the workbench model protocol.

Run in the model's own environment. A dataset contract is required: matching
vector dimensions alone does not establish matching robot/control semantics.
"""

import argparse
import base64
import contextlib
import io
import json
import random
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
from PIL import Image

from .contracts import EnvironmentSpec
from .lerobot_export import dataset_contract


class LeRobotPolicy:
    def __init__(self, checkpoint, contract_path, *, device="cpu", revision=None):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        source = checkpoint
        if revision and not Path(checkpoint).is_dir():
            from huggingface_hub import snapshot_download

            checkpoint = snapshot_download(
                checkpoint, revision=revision, allow_patterns=["*.json", "*.safetensors", "*.model"]
            )
        self.torch = torch
        self.dataset_metadata = json.loads(Path(contract_path).read_text())
        config = PreTrainedConfig.from_pretrained(checkpoint)
        config.device = device
        self.policy = get_policy_class(config.type).from_pretrained(checkpoint, config=config)
        self.policy.to(device).eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            config,
            pretrained_path=checkpoint,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        self.features = config.input_features
        self.metadata = {
            "checkpoint_source": source,
            "revision": revision,
            "policy_type": config.type,
            "lerobot": metadata.version("lerobot"),
            "torch": str(torch.__version__),
            "device": device,
        }
        if config.type == "act":
            self.metadata.update(uses_instruction=False, state_policy=True)
        self.ready = False

    def reset(self, value, seed=0):
        if type(seed) is not int or seed < 0:
            raise ValueError("Policy seed must be a nonnegative integer")
        self.torch.manual_seed(seed % (2**63))
        np.random.seed(seed % (2**32))
        random.seed(seed)
        spec = EnvironmentSpec.from_dict(value)
        if dataset_contract(spec) != self.dataset_metadata["dataset_contract"]:
            raise ValueError("Checkpoint dataset contract does not match this robot/environment")
        expected = {"observation.state": (len(spec.state_names),)}
        for camera, key in self.dataset_metadata["camera_keys"].items():
            height, width, _ = spec.camera_shapes[camera]
            expected[f"observation.images.{key}"] = (3, height, width)
        for key, feature in self.features.items():
            if key not in expected or tuple(feature.shape) != expected[key]:
                raise ValueError(f"Checkpoint input is not available from this environment: {key}")
        action_feature = self.policy.config.output_features.get("action")
        if action_feature is None or tuple(action_feature.shape) != (len(spec.action_names),):
            raise ValueError("Checkpoint action dimensions do not match the native controller")
        self.policy.reset()
        for processor in (self.preprocess, self.postprocess):
            if hasattr(processor, "reset"):
                processor.reset()
        self.ready = True

    def act(self, request):
        if not self.ready:
            raise RuntimeError("Reset and acknowledge the environment contract before inference")
        batch = {
            "observation.state": self.torch.tensor(request["state"], dtype=self.torch.float32),
            "task": request["instruction"],
        }
        for camera, key in self.dataset_metadata["camera_keys"].items():
            feature = f"observation.images.{key}"
            if feature not in self.features:
                continue
            encoded = request["images"][camera]
            if encoded["encoding"] != "png":
                raise ValueError("Model process expects PNG camera frames")
            with Image.open(io.BytesIO(base64.b64decode(encoded["data"], validate=True))) as image:
                pixels = np.array(image.convert("RGB"))
            batch[feature] = self.torch.from_numpy(pixels).permute(2, 0, 1).float() / 255
        with self.torch.inference_mode():
            action = self.postprocess(self.policy.select_action(self.preprocess(batch)))
        action = action.detach().cpu().numpy()
        if action.ndim == 2 and action.shape[0] == 1:
            action = action[0]
        if action.ndim != 1 or not np.isfinite(action).all():
            raise ValueError("Checkpoint produced a nonfinite or incorrectly shaped action")
        return action.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--contract",
        type=Path,
        required=True,
        help="robogogogo.json from the checkpoint's training dataset export",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--revision")
    args = parser.parse_args()
    # Keep stdout exclusively for protocol messages, even when dependencies print.
    with contextlib.redirect_stdout(sys.stderr):
        model = LeRobotPolicy(
            args.checkpoint, args.contract, device=args.device, revision=args.revision
        )
    for line in sys.stdin:
        request = json.loads(line)
        try:
            with contextlib.redirect_stdout(sys.stderr):
                if request["type"] == "reset":
                    model.reset(request["environment"], seed=request["seed"])
                    response = dict(id=request["id"], ready=True, metadata=model.metadata)
                elif request["type"] == "observation":
                    response = dict(id=request["id"], action=model.act(request))
                else:
                    raise ValueError("Unknown model request type")
        except Exception as error:
            response = dict(id=request["id"], error=f"{type(error).__name__}: {error}")
        print(json.dumps(response, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
