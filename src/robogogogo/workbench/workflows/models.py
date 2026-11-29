"""Model recipes pin checkpoint weights and reviewed inference code independently."""

import hashlib
import json
import re
from pathlib import Path

OPENVLA_CODE_REPO = "openvla/openvla-7b"
OPENVLA_CODE_REVISION = "47a0ec7fc4ec123775a391911046cf33cf9ed83f"
RECIPES = [
    dict(
        id="openvla-libero-spatial",
        name="OpenVLA 7B · LIBERO Spatial",
        repository="openvla/openvla-7b-finetuned-libero-spatial",
        revision="962318cec55ac10993ff0f5f43eda9a270b4c873",
        adapter="openvla-libero",
        runtime="openvla",
        suite="libero_spatial",
        code_repository=OPENVLA_CODE_REPO,
        code_revision=OPENVLA_CODE_REVISION,
        approximate_download_gb=15.1,
        recommended_vram_gb=20,
        license="mit",
        description="Published task-finetuned VLA. Runs locally on a CUDA GPU with the LIBERO Panda controller.",
        url="https://huggingface.co/openvla/openvla-7b-finetuned-libero-spatial",
    )
]


def recipe(parameters):
    identity = parameters.get("recipe", "openvla-libero-spatial")
    values = {item["id"]: item for item in RECIPES}
    if identity not in values:
        raise ValueError(
            "Choose a supported model recipe; arbitrary model IDs require a compatible adapter"
        )
    item = dict(values[identity])
    custom = parameters.get("repository")
    if custom:
        if not isinstance(custom, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", custom
        ):
            raise ValueError("Use a Hugging Face owner/model ID")
        revision = parameters.get("revision", "main")
        if not isinstance(revision, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", revision):
            raise ValueError("Use a valid model revision or commit")
        item.update(
            repository=custom,
            revision=revision,
            id="custom-openvla-" + hashlib.sha256(custom.encode()).hexdigest()[:12],
            name="Custom OpenVLA checkpoint",
            curated=False,
            license=None,
            url=f"https://huggingface.co/{custom}",
        )
    local = parameters.get("local_path")
    if local:
        if not isinstance(local, str):
            raise ValueError("Local checkpoint path must be a string")
        item.update(
            local_path=local,
            revision=None,
            repository=None,
            curated=False,
            name="Local OpenVLA checkpoint",
            license=None,
            url=None,
        )
    return item


def validate_pair(item, config):
    if (
        config.backend != "libero"
        or config.task.split("/")[0] != item["suite"]
        or config.robots != ("Panda",)
    ):
        raise ValueError(
            "OpenVLA Spatial requires LIBERO Spatial with its native Panda robot; choose the matching task"
        )
    if "agentview" not in config.cameras or config.camera_size != (256, 256):
        raise ValueError("OpenVLA LIBERO expects an agentview camera at 256×256")
    if config.control_hz != 20 or config.kwargs.get("controller", "OSC_POSE") != "OSC_POSE":
        raise ValueError("OpenVLA LIBERO requires the native OSC_POSE controller at 20 Hz")


def download(item, directory):
    """Safe tensor weights only. User checkpoint repositories never supply runtime code."""
    from huggingface_hub import hf_hub_download, snapshot_download

    if item.get("local_path"):
        folder = Path(item["local_path"]).expanduser().resolve()
        if not folder.is_dir():
            raise ValueError("Local OpenVLA checkpoint directory does not exist")
    else:
        metadata_path = hf_hub_download(
            item["repository"], "config.json", revision=item["revision"]
        )
        metadata = json.loads(Path(metadata_path).read_text())
        if metadata.get("model_type") != "openvla" or item["suite"] not in metadata.get(
            "norm_stats", {}
        ):
            raise ValueError(
                "This model needs a different adapter; it is not an OpenVLA Spatial checkpoint"
            )
        folder = Path(
            snapshot_download(
                item["repository"],
                revision=item["revision"],
                local_dir=directory,
                allow_patterns=["*.json", "*.safetensors", "tokenizer.model"],
            )
        )
    config = json.loads((folder / "config.json").read_text())
    if config.get("model_type") != "openvla" or item["suite"] not in config.get("norm_stats", {}):
        raise ValueError("Checkpoint is not an OpenVLA model with LIBERO Spatial action statistics")
    if not any(folder.glob("*.safetensors")):
        raise ValueError("Checkpoint does not contain safetensors weights")
    return folder
