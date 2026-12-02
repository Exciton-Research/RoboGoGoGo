"""Model recipes pin checkpoint weights and reviewed inference code independently."""

import hashlib
import json
import re
from pathlib import Path

from ...packages.builtins import model_recipes
from ..checkpoint_files import local_processors, validate_fingerprints

OPENVLA_CODE_REPO = "openvla/openvla-7b"
OPENVLA_CODE_REVISION = "47a0ec7fc4ec123775a391911046cf33cf9ed83f"
RECIPES = model_recipes()


def model_config(config, item, *, experimental_transfer=False):
    """Make recipe preprocessing explicit without changing the requested task/goal."""
    from dataclasses import replace

    if item["adapter"] in ("ufactory-reach", "diffusion-toolhang-state", "sb3-panda-tqc"):
        return config
    kwargs = dict(config.kwargs)
    if item["adapter"] == "lerobot-libero":
        kwargs["state_mode"] = "eef"
        if experimental_transfer and config.backend == "robosuite":
            kwargs["policy_profile"] = "libero-osc"
        return replace(
            config,
            cameras=("agentview", "robot0_eye_in_hand"),
            camera_size=(256, 256),
            control_hz=20,
            kwargs=kwargs,
        )
    return replace(config, camera_size=(256, 256), control_hz=20)


def recipe(parameters):
    identity = parameters.get("recipe", "openvla-libero-spatial")
    values = {item["id"]: item for item in RECIPES}
    if identity not in values:
        raise ValueError(
            "Choose a supported model recipe; arbitrary model IDs require a compatible adapter"
        )
    item = dict(values[identity])
    item["base_recipe"] = identity
    if (
        identity in ("ufactory-ddpg-reach", "diffusion-toolhang")
        or item["adapter"] == "sb3-panda-tqc"
    ) and (parameters.get("repository") or parameters.get("local_path")):
        raise ValueError(
            "This reviewed profile accepts only its pinned, checksum-verified checkpoint"
        )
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
            id="custom-checkpoint-" + hashlib.sha256(custom.encode()).hexdigest()[:12],
            name="Custom compatible checkpoint",
            curated=False,
            status="unverified",
            validation="Custom checkpoint; no native task validation is claimed for these weights.",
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
            status="unverified",
            validation="Local checkpoint; no native task validation is claimed for these weights.",
            name="Local compatible checkpoint",
            license=None,
            url=None,
        )
    expected = parameters.get("expected_local_file_sha256")
    if expected is not None:
        if not item.get("local_path"):
            raise ValueError("A local checkpoint file guard requires a local checkpoint directory")
        item["expected_local_file_sha256"] = validate_fingerprints(expected)
    return item


def validate_pair(item, config):
    if item["adapter"] == "sb3-panda-tqc":
        from ..sb3_panda import validate_config

        validate_config(config, item["task"])
        return
    if item["adapter"] == "diffusion-toolhang-state":
        from ..diffusion_toolhang import validate_config

        validate_config(config)
        return
    if item["adapter"] == "ufactory-reach":
        from .graph import task_config

        expected = task_config({"preset": "ufactory-xarm6-reach"})
        if (config.backend, config.task, config.robots, config.control_hz, config.kwargs) != (
            expected.backend,
            expected.task,
            expected.robots,
            expected.control_hz,
            expected.kwargs,
        ):
            raise ValueError(
                "UFACTORY DDPG requires the native xArm6 Reach 25 Hz numeric-goal contract"
            )
        return
    transfer = (
        config.backend == "robosuite"
        and item.get("experimental_transfer")
        and item["adapter"] == "lerobot-libero"
    )
    if transfer:
        if config.robots != ("Panda",) or config.kwargs.get("policy_profile") != "libero-osc":
            raise ValueError(
                "Experimental transfer currently requires the fixed Panda LIBERO-OSC profile; other embodiments need their own declared adapter"
            )
        if (
            config.kwargs.get("state_mode") != "eef"
            or config.camera_size != (256, 256)
            or not {"agentview", "robot0_eye_in_hand"} <= set(config.cameras)
            or config.control_hz != 20
        ):
            raise ValueError(
                "Experimental transfer requires two 256px cameras, EEF state and the 20 Hz native controller"
            )
        return
    suite = config.task.split("/")[0]
    allowed_suite = (
        suite == item["suite"]
        if item["suite"] != "libero"
        else suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90")
    )
    if config.backend != "libero" or not allowed_suite or config.robots != ("Panda",):
        raise ValueError(
            f"{item['name']} requires LIBERO Panda with its supported native tasks; choose a compatible environment"
        )
    if "agentview" not in config.cameras or config.camera_size != (256, 256):
        raise ValueError("LIBERO policy recipes require an agentview camera at 256×256")
    if config.control_hz != 20 or config.kwargs.get("controller", "OSC_POSE") != "OSC_POSE":
        raise ValueError("LIBERO policy recipes require the native OSC_POSE controller at 20 Hz")
    if item["adapter"] == "lerobot-libero" and (
        "robot0_eye_in_hand" not in config.cameras or config.kwargs.get("state_mode") != "eef"
    ):
        raise ValueError(
            "The LeRobot LIBERO adapter requires both policy cameras and state_mode=eef; use its starter workflow or Apply model to environment"
        )


def compatible_policy_recipes(config):
    """Adapter availability for this exact robot/task; never a success prediction."""
    result = []
    for item in RECIPES:
        try:
            validate_pair(item, model_config(config, item))
        except ValueError:
            continue
        result.append(item["id"])
    return result


def validate_local_checkpoint(item):
    """Check local files on the execution host before starting simulator setup."""
    folder = Path(item["local_path"]).expanduser().resolve()
    if not (folder / "config.json").is_file():
        raise ValueError(
            "Select the local checkpoint snapshot directory containing config.json, not its parent cache directory"
        )
    config = json.loads((folder / "config.json").read_text())
    if not isinstance(config, dict):
        raise ValueError("Checkpoint config.json must contain an object")
    if item.get("architecture", "openvla") == "openvla":
        if config.get("model_type") != "openvla" or item["suite"] not in config.get(
            "norm_stats", {}
        ):
            raise ValueError(
                "Local checkpoint must be OpenVLA with the selected suite's action statistics"
            )
        if not any(folder.glob("*.safetensors")):
            raise ValueError("Local checkpoint is missing safetensors weights")
    else:
        if config.get("type") != item["architecture"]:
            raise ValueError("Local checkpoint architecture differs from the selected recipe")
        for name in ("model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"):
            if not (folder / name).is_file():
                raise ValueError(f"Local checkpoint is missing {name}")
        local_processors(folder)
    return folder


def download(item, directory):
    """Safe tensor weights only. User checkpoint repositories never supply runtime code."""
    from huggingface_hub import hf_hub_download, snapshot_download

    if item.get("architecture") == "sb3-panda-tqc":
        from ..sb3_panda import convert_checkpoint

        task = item["task"]
        checkpoint = hf_hub_download(
            item["repository"], f"tqc-Panda{task}-v1/policy.pth", revision=item["revision"]
        )
        return convert_checkpoint(checkpoint, directory, task)

    if item.get("architecture") == "diffusion-toolhang-transformer":
        from ..diffusion_toolhang import download_checkpoint

        return download_checkpoint(directory)

    if item.get("architecture") == "ufactory-ddpg":
        from ..ufactory_policy import convert_checkpoint

        checkpoint = hf_hub_download(
            item["repository"], "ddpg-XArm6Reach-v3.pkl", revision=item["revision"]
        )
        return convert_checkpoint(checkpoint, directory)
    if item.get("architecture", "openvla") != "openvla":
        if item.get("local_path"):
            folder = validate_local_checkpoint(item)
        else:
            folder = Path(
                snapshot_download(
                    item["repository"],
                    revision=item["revision"],
                    local_dir=directory,
                    allow_patterns=["*.json", "*.safetensors", "tokenizer.model"],
                )
            )
        if not (folder / "config.json").is_file():
            raise ValueError("Checkpoint is missing config.json")
        config = json.loads((folder / "config.json").read_text())
        if (
            config.get("type") != item["architecture"]
            or not (folder / "model.safetensors").is_file()
        ):
            raise ValueError("Checkpoint architecture/weights do not match the selected recipe")
        for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
            if not (folder / name).is_file():
                raise ValueError(f"Checkpoint is missing its saved {name}")
        local_processors(folder)
        if item.get("backbone_repository"):
            snapshot_download(
                item["backbone_repository"],
                revision=item["backbone_revision"],
                allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
            )
        if item["architecture"] == "pi05":
            from ..paligemma import tokenizer_path

            tokenizer_path(folder)
        return folder
    if item.get("local_path"):
        folder = validate_local_checkpoint(item)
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
