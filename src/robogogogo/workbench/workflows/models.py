"""Model recipes pin checkpoint weights and reviewed inference code independently."""

import hashlib
import json
import re
from pathlib import Path

from ..checkpoint_files import local_processors, validate_fingerprints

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
RECIPES[0].update(
    family="OpenVLA",
    architecture="openvla",
    role="policy",
    status="verified",
    validation="One fresh LIBERO Spatial task-0, seed-0 trial succeeded in 86 steps (220-step budget); not a benchmark average.",
)
RECIPES.extend(
    [
        dict(
            id="smolvla-libero",
            name="SmolVLA · LIBERO",
            family="SmolVLA",
            architecture="smolvla",
            backbone_repository="HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
            backbone_revision="4cde9d208e19519c36917aa170fffc7e381aa0ad",
            role="policy",
            repository="lerobot/smolvla_libero",
            revision="a24f1f380461b665158d52acd140152c79e8b36d",
            adapter="lerobot-libero",
            runtime="vla-lerobot",
            suite="libero",
            approximate_download_gb=0.91,
            recommended_vram_gb=8,
            license="apache-2.0",
            status="native-smoke-verified",
            validation="One fresh LIBERO Spatial task-0, seed-0 trial succeeded in 78 steps (220-step budget); not a benchmark average.",
            description="Published LIBERO checkpoint through LeRobot's saved processors and two-camera EEF adapter.",
            url="https://huggingface.co/lerobot/smolvla_libero",
        ),
        dict(
            id="pi05-libero",
            name="π0.5 · LIBERO",
            family="π0.5",
            architecture="pi05",
            role="policy",
            repository="lerobot/pi05-libero",
            revision="9ba5431256f4136a01c224ab0307b0d3035cc92c",
            adapter="lerobot-libero",
            runtime="vla-lerobot",
            suite="libero",
            approximate_download_gb=9.36,
            recommended_vram_gb=16,
            license="gemma",
            status="native-smoke-verified",
            validation="One fresh LIBERO Spatial task-0, seed-0 trial succeeded in 75 steps (220-step budget); not a benchmark average.",
            description="Published LIBERO checkpoint with saved normalization, chunked actions and an 8D EEF state.",
            url="https://huggingface.co/lerobot/pi05-libero",
        ),
    ]
)

RECIPES.append(
    dict(
        id="ufactory-ddpg-reach",
        name="DDPG · xArm6 Reach",
        family="DDPG",
        architecture="ufactory-ddpg",
        role="policy",
        repository="UFACTORY-Developer/ddpg-XArm6Reach-v3",
        revision="afe6746bdd66fe0c2e69785018ad96060405f9a1",
        adapter="ufactory-reach",
        runtime="ufactory",
        suite="ufactory",
        preset="ufactory-xarm6-reach",
        default_device="cpu",
        language_conditioned=False,
        environment_label="xArm6 · native PyBullet Reach (numeric target)",
        approximate_download_gb=0.026,
        recommended_vram_gb=0,
        license="mit",
        status="native-smoke-verified",
        validation="CPU integration checks: native xArm6 Reach seeds 0–19, 400-step cap; 20/20 targets reached in 6–13 steps. Four fresh recorded workflow trials also passed. Small software validation; not language or general-purpose capability.",
        description="Vendor-published goal-conditioned state policy. Follows a numeric reach target; does not interpret language.",
        url="https://huggingface.co/UFACTORY-Developer/ddpg-XArm6Reach-v3",
    )
)

RECIPES.append(
    dict(
        id="diffusion-toolhang",
        name="Diffusion Policy · ToolHang",
        family="Diffusion Policy",
        architecture="diffusion-toolhang-transformer",
        role="policy",
        repository="real-stanford/diffusion_policy",
        revision="a0ebb5aec0da31c5f2f18be326e73275460e17c855b9a6bc1ad264c929922fff",
        adapter="diffusion-toolhang-state",
        runtime="diffusion-toolhang",
        suite="robosuite-toolhang",
        preset="panda-toolhang-policy",
        default_device="cpu",
        language_conditioned=False,
        example_seed=100001,
        published_step_budget=700,
        environment_label="Panda · ToolHang · robosuite 1.4.1 · full simulator state",
        approximate_download_gb=0.144,
        recommended_vram_gb=0,
        license=None,
        status="native-smoke-verified",
        validation="Fresh workbench trials: Panda ToolHang seeds 100001, 0 and 1 reached the native assembly criterion in 339, 427 and 447 steps (700-step cap). The 400-step starter uses selected test seed 100001. Full simulator-state input; no language-following or Sawyer transfer claim.",
        description="Trained assembly policy for this ToolHang/Panda contract. Uses object poses and assembly flags; no image or language input. Other robots require another policy.",
        url="https://diffusion-policy.cs.columbia.edu/data/experiments/low_dim/tool_hang_ph/diffusion_policy_transformer/",
    )
)


for _item in RECIPES:
    _successes = {"openvla-libero-spatial": 5, "smolvla-libero": 5, "pi05-libero": 6}.get(
        _item["id"]
    )
    if _successes is not None:
        _item["validation"] = (
            "Fresh integration checks: LIBERO Spatial tasks 0–2, seeds 0 and 1, "
            f"400-step budget; {_successes}/6 native task checks reached, no execution errors. "
            "Small software validation, not a benchmark ranking."
        )


def model_config(config, item, *, experimental_transfer=False):
    """Make recipe preprocessing explicit without changing the requested task/goal."""
    from dataclasses import replace

    if item["adapter"] in ("ufactory-reach", "diffusion-toolhang-state"):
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
    if identity in ("ufactory-ddpg-reach", "diffusion-toolhang") and (
        parameters.get("repository") or parameters.get("local_path")
    ):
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
