"""Pinned ToolHang state policy from the official Diffusion Policy release.

The training input includes object poses and assembly predicates. This is a
single-task policy, not a VLA or a language-following policy.
"""

import argparse
import collections
import contextlib
import hashlib
import json
import sys
import typing
import urllib.request
from pathlib import Path

import numpy as np

CHECKPOINT_URL = "https://diffusion-policy.cs.columbia.edu/data/experiments/low_dim/tool_hang_ph/diffusion_policy_transformer/train_0/checkpoints/epoch%3D4600-test_mean_score%3D1.000.ckpt"
CHECKPOINT_SHA256 = "a0ebb5aec0da31c5f2f18be326e73275460e17c855b9a6bc1ad264c929922fff"
CODE_REVISION = "5ba07ac6661db573af695b419a7947ecb704690f"
PROFILE = "diffusion-toolhang"
STATE_NAMES = (
    tuple(
        f"object.{obj}.{part}.{axis}"
        for obj in ("base", "frame", "tool")
        for part, axes in (
            ("position", "xyz"),
            ("quaternion", "xyzw"),
            ("relative_position", "xyz"),
            ("relative_quaternion", "xyzw"),
        )
        for axis in axes
    )
    + ("object.frame_assembled", "object.tool_on_frame")
    + tuple(
        f"robot0.{part}.{axis}"
        for part, axes in (
            ("eef_position", "xyz"),
            ("eef_quaternion", "xyzw"),
            ("gripper_qpos", "01"),
        )
        for axis in axes
    )
)


def validate_config(config):
    if (
        config.backend != "robosuite"
        or config.task != "ToolHang"
        or config.robots != ("Panda",)
        or config.control_hz != 20
        or config.kwargs != {"policy_profile": PROFILE, "state_mode": "toolhang-state"}
    ):
        raise ValueError(
            "This trained ToolHang policy requires its Panda, robosuite 1.4.1, 20 Hz full-state/absolute-OSC profile. Sawyer and other tasks require their own policy."
        )


def convert_checkpoint(checkpoint, directory):
    """Only the checksum-pinned publisher file can enter the restricted loader."""
    import torch
    from dill._dill import _load_type
    from omegaconf import DictConfig, ListConfig
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.nodes import AnyNode
    from safetensors.torch import save_file

    checkpoint, directory = Path(checkpoint), Path(directory)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ValueError("Published ToolHang checkpoint checksum mismatch")
    with torch.serialization.safe_globals(
        [
            DictConfig,
            ListConfig,
            ContainerMetadata,
            Metadata,
            AnyNode,
            typing.Any,
            dict,
            list,
            collections.defaultdict,
            _load_type,
        ]
    ):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    weights = payload["state_dicts"]["ema_model"]
    directory.mkdir(parents=True, exist_ok=True)
    pending = directory / "model.safetensors.pending"
    save_file(
        {key: value.detach().cpu().contiguous().clone() for key, value in weights.items()},
        str(pending),
    )
    pending.replace(directory / "model.safetensors")
    (directory / "config.json").write_text(
        json.dumps(
            {
                "type": PROFILE,
                "source_sha256": CHECKPOINT_SHA256,
                "state_names": STATE_NAMES,
                "action_representation": "absolute position, rotation_6d, gripper",
                "uses_instruction": False,
            },
            indent=2,
        )
    )
    return directory


def download_checkpoint(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "publisher.ckpt"
    if (
        not checkpoint.is_file()
        or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CHECKPOINT_SHA256
    ):
        pending = checkpoint.with_suffix(".download")
        digest = hashlib.sha256()
        with (
            urllib.request.urlopen(CHECKPOINT_URL, timeout=60) as response,
            pending.open("wb") as output,
        ):
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("Published ToolHang download checksum mismatch")
        pending.replace(checkpoint)
    return convert_checkpoint(checkpoint, directory)


def native_action(action):
    """Match PyTorch3D's row-based 6D rotation conversion without its native SDK."""
    from scipy.spatial.transform import Rotation

    # Preserve the checkpoint's float32 rotation arithmetic before SciPy's
    # matrix projection, matching the publisher's conversion path.
    action = np.asarray(action)
    if action.shape != (10,) or not np.isfinite(action).all():
        raise ValueError("ToolHang model must return 10 finite absolute-action values")
    first, second = action[3:6], action[6:9]
    if np.linalg.norm(first) < 1e-8:
        raise ValueError("Degenerate ToolHang rotation prediction")
    first = first / np.linalg.norm(first)
    second = second - np.dot(first, second) * first
    if np.linalg.norm(second) < 1e-8:
        raise ValueError("Degenerate ToolHang rotation prediction")
    second /= np.linalg.norm(second)
    matrix = np.stack([first, second, np.cross(first, second)])
    return np.r_[action[:3], Rotation.from_matrix(matrix).as_rotvec(), np.clip(action[-1], -1, 1)]


class ToolHangPolicy:
    def __init__(self, checkpoint):
        import torch
        from diffusers import DDPMScheduler
        from diffusion_policy.model.diffusion.transformer_for_diffusion import (
            TransformerForDiffusion,
        )
        from diffusion_policy.policy.diffusion_transformer_lowdim_policy import (
            DiffusionTransformerLowdimPolicy,
        )
        from safetensors.torch import load_file

        self.torch = torch
        torch.set_num_threads(2)
        folder = Path(checkpoint)
        config = json.loads((folder / "config.json").read_text())
        if config.get("type") != PROFILE or config.get("source_sha256") != CHECKPOINT_SHA256:
            raise ValueError("Select the reviewed, converted ToolHang checkpoint")
        model = TransformerForDiffusion(
            input_dim=10,
            output_dim=10,
            horizon=10,
            n_obs_steps=2,
            cond_dim=53,
            n_layer=8,
            n_head=4,
            n_emb=256,
            p_drop_emb=0.0,
            p_drop_attn=0.3,
            causal_attn=True,
            time_as_cond=True,
            obs_as_cond=True,
            n_cond_layers=0,
        )
        scheduler = DDPMScheduler(
            num_train_timesteps=100,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="squaredcos_cap_v2",
            variance_type="fixed_small",
            clip_sample=True,
            prediction_type="epsilon",
        )
        self.policy = DiffusionTransformerLowdimPolicy(
            model,
            scheduler,
            horizon=10,
            obs_dim=53,
            action_dim=10,
            n_action_steps=8,
            n_obs_steps=2,
            num_inference_steps=100,
            obs_as_cond=True,
            pred_action_steps_only=False,
        )
        self.policy.load_state_dict(load_file(str(folder / "model.safetensors")))
        self.policy.eval()
        self.metadata = {
            "family": "Diffusion Policy",
            "state_policy": True,
            "uses_instruction": False,
            "privileged_state": True,
            "observation_scope": "Full simulator state: object poses, relative poses, assembly flags, EEF pose and gripper state. No image or language input.",
            "source_checkpoint_sha256": CHECKPOINT_SHA256,
            "code_revision": CODE_REVISION,
            "action_chunk_steps": 8,
            "device": "cpu",
            "training_task": "ToolHang · Panda · absolute OSC",
            "published_step_budget": 700,
        }
        self.ready = False

    def reset(self, environment, seed):
        from .contracts import EnvironmentSpec

        spec = EnvironmentSpec.from_dict(environment)
        validate_config(spec.config)
        if (
            spec.state_names != STATE_NAMES
            or spec.action_semantics.get("representation") != "absolute_eef_world_pose"
            or spec.backend_version != "1.4.1"
        ):
            raise ValueError(
                "ToolHang policy requires its declared observation and absolute-action semantics"
            )
        self.spec = spec
        self.torch.manual_seed(seed % (2**63))
        self.policy.reset()
        self.history, self.actions = collections.deque(maxlen=2), collections.deque()
        self.ready = True

    def act(self, request):
        if not self.ready:
            raise RuntimeError("Reset the ToolHang policy before inference")
        state = np.asarray(request["state"], dtype=np.float32)
        if state.shape != (53,) or not np.isfinite(state).all():
            raise ValueError("ToolHang requires its explicit 53D full simulator state")
        self.history.append(state)
        if len(self.history) == 1:
            self.history.append(state)
        if not self.actions:
            with self.torch.inference_mode():
                chunk = (
                    self.policy.predict_action(
                        {"obs": self.torch.from_numpy(np.stack(self.history)[None])}
                    )["action"][0]
                    .cpu()
                    .numpy()
                )
            self.actions.extend(chunk)
        return self.spec.validate_action(native_action(self.actions.popleft())).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        model = ToolHangPolicy(args.checkpoint)
    for line in sys.stdin:
        request = json.loads(line)
        try:
            with contextlib.redirect_stdout(sys.stderr):
                if request["type"] == "reset":
                    model.reset(request["environment"], request["seed"])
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
