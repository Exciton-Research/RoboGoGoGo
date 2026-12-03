"""Data-only native release verification and graph contracts shared by publishers and apps."""

import hashlib
import json
import re
from pathlib import Path, PurePosixPath

SCHEMA = "robopolicy-model-release-v1"
MAX_METADATA = 8_000_000
REQUIRED = {
    "README.md",
    "LICENSE",
    "external-checkpoint.json",
    "provenance.json",
    "results/evaluation.json",
    "workbench.json",
    "model.safetensors",
}


def digest(file):
    with Path(file).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(release):
    if release.get("schema") != SCHEMA:
        raise ValueError("Expected a robopolicy-model-release-v1 release.json")
    files = release.get("files")
    if not isinstance(files, dict) or not REQUIRED <= files.keys() or len(files) > 256:
        raise ValueError("Release inventory is incomplete or too large")
    for name, entry in files.items():
        path = PurePosixPath(name)
        if (
            path.is_absolute()
            or any(p.startswith(".") for p in path.parts)
            or "\\" in name
            or path.as_posix() != name
            or (
                name != "LICENSE"
                and path.suffix not in {".json", ".safetensors", ".md", ".txt", ".mp4", ".model"}
            )
        ):
            raise ValueError("Release inventory must contain relative data-only paths")
        if (
            not isinstance(entry, dict)
            or type(entry.get("bytes")) is not int
            or entry["bytes"] < 0
            or not re.fullmatch(r"[0-9a-f]{64}", entry.get("sha256", ""))
        ):
            raise ValueError("Release inventory requires exact byte sizes and SHA256 hashes")
    if not re.fullmatch(r"[\w.-]{1,96}", release.get("model_id", "")) or not re.fullmatch(
        r"\d+\.\d+\.\d+", release.get("version", "")
    ):
        raise ValueError("Invalid release identity")
    return files


def verify(folder, expected=None):
    folder = Path(folder).resolve()
    manifest = folder / "release.json"
    if manifest.stat().st_size > MAX_METADATA:
        raise ValueError("Release manifest exceeds 8 MB")
    if expected and digest(manifest) != expected:
        raise ValueError("Release manifest changed since inspection")
    release = json.loads(manifest.read_text())
    for name, entry in inventory(release).items():
        file = folder / name
        if not file.resolve().is_relative_to(folder):
            raise ValueError("Release file escapes its directory")
        if file.stat().st_size != entry["bytes"] or digest(file) != entry["sha256"]:
            raise ValueError(f"Release checksum changed: {name}")
    actual = {
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.is_file() and ".cache" not in p.relative_to(folder).parts
    }
    if actual != {"release.json", *release["files"]}:
        raise ValueError("Release contains unlisted files")
    return release


def supported_binding(binding, descriptor, files, *, platform_version):
    minimum = binding.get("minimum_robogogogo", "0.18.0")
    version_supported = bool(re.fullmatch(r"\d+\.\d+\.\d+", minimum)) and (
        tuple(map(int, minimum.split("."))) <= tuple(map(int, platform_version.split(".")))
    )
    if (
        version_supported
        and binding.get("status") == "supported"
        and binding.get("adapter") in {"sb3-online", "tdmpc2-native"}
    ):
        if binding["adapter"] == "tdmpc2-native":
            from .model_based import PROFILE, RUNTIME

            expected_format = "tdmpc2-safetensors"
        else:
            from .online import PROFILE, RUNTIME

            expected_format = "sb3-sac-safetensors"

        if (
            binding.get("profile") != PROFILE
            or binding.get("runtime_versions") != RUNTIME
            or descriptor.get("format") != expected_format
            or descriptor.get("profile") != PROFILE
        ):
            return False
        if (
            not {"environment.json", "actor.json", "normalization.json", "model.safetensors"}
            <= files.keys()
        ):
            raise ValueError(
                "SAC release needs its exact actor, normalization and environment files"
            )
        if (
            binding.get("environment") != "environment.json"
            or descriptor.get("environment") != "environment.json"
            or binding.get("environment_sha256") != files["environment.json"]["sha256"]
            or descriptor.get("environment_sha256") != binding["environment_sha256"]
            or descriptor.get("checkpoint") != "model.safetensors"
            or descriptor.get("checkpoint_sha256") != files["model.safetensors"]["sha256"]
        ):
            raise ValueError("SAC binding differs from its verified native files")
        return True
    if (
        version_supported
        and binding.get("status") == "supported"
        and binding.get("adapter") == "lerobot-libero"
    ):
        from .libero_profiles import MODEL_RUNTIME, PROFILE

        assets = descriptor.get("model_assets") or {}
        supported = (
            binding.get("profile") == PROFILE
            and binding.get("runtime_versions") == MODEL_RUNTIME
            and descriptor.get("format") == "lerobot-pretrained"
            and descriptor.get("policy_type") == "pi05"
            and descriptor.get("checkpoint") == "."
            and assets.get("path") == "assets/tokenizer"
        )
        if not supported:
            return False
        required = {
            "environment.json",
            "config.json",
            "model.safetensors",
            "policy_preprocessor.json",
            "policy_postprocessor.json",
        }
        if (
            not required <= files.keys()
            or binding.get("environment") != "environment.json"
            or descriptor.get("environment") != "environment.json"
            or binding.get("environment_sha256") != files["environment.json"]["sha256"]
            or descriptor.get("environment_sha256") != binding["environment_sha256"]
            or descriptor.get("files", {}).get("model.safetensors")
            != files["model.safetensors"]["sha256"]
            or not assets.get("source", {}).get("downloaded_files")
        ):
            raise ValueError("LIBERO binding differs from the verified model files")
        for name, expected in assets["source"]["downloaded_files"].items():
            if files.get("assets/tokenizer/" + name, {}).get("sha256") != expected:
                raise ValueError("LIBERO tokenizer differs from the verified model files")
        return True
    supported = (
        version_supported
        and binding.get("status") == "supported"
        and binding.get("adapter") == "robomimic"
        and descriptor.get("format") == "robomimic-safetensors"
        and binding.get("runtime_versions")
        == {"robomimic": "0.5.0", "robosuite": "1.5.1", "mujoco": "3.3.7"}
    )
    if supported:
        if (
            "environment.json" not in files
            or binding.get("environment") != "environment.json"
            or descriptor.get("environment") != "environment.json"
            or binding.get("environment_sha256") != files["environment.json"]["sha256"]
            or descriptor.get("environment_sha256") != binding["environment_sha256"]
            or descriptor.get("checkpoint") != "model.safetensors"
            or descriptor.get("checkpoint_sha256") != files["model.safetensors"]["sha256"]
        ):
            raise ValueError("Simulation binding differs from the verified model files")
    return supported


def workflow_graph(inspected, parameters, definition_path, *, steps=400, seeds=None):
    definition = inspected["definition"]
    policy = {
        "id": "policy",
        "type": "policy",
        "position": {"x": 350, "y": 250},
        "parameters": parameters,
    }
    if inspected["binding"].get("adapter") in {"sb3-online", "tdmpc2-native"}:
        import copy

        if inspected["binding"]["adapter"] == "tdmpc2-native":
            from .model_based import validate_definition
        else:
            from .online import validate_definition

        validate_definition(definition)
        config = copy.deepcopy(definition["task_config"])
        config["max_steps"] = steps
        config["cameras"] = ["agentview"] if config["backend"] == "robosuite" else ["scene"]
        config["camera_size"] = [320, 480]
    elif inspected["binding"].get("adapter") == "lerobot-libero":
        import copy

        from .libero_profiles import validate_definition

        validate_definition(definition)
        config = copy.deepcopy(definition["task_config"])
        config["max_steps"] = steps
    else:
        kwargs = definition["env_metadata"]["env_kwargs"]
        config = {
            "backend": "gymnasium",
            "task": "robogogogo.environments.robomimic:RoboGoGoGoRobomimic-v0",
            "instruction": definition["instruction"],
            "robots": kwargs["robots"],
            "control_hz": kwargs["control_freq"],
            "max_steps": steps,
            "cameras": [],
            "camera_size": [256, 256],
            "kwargs": {
                "definition": str(definition_path),
                "definition_sha256": inspected["binding"]["environment_sha256"],
                "state_keys": ["state"],
                "image_keys": {
                    "scene": "rgb",
                    **{key: key for key in definition["observation_modalities"].get("rgb", [])},
                },
                "success_key": "success",
                "max_steps": steps,
            },
        }
    nodes = [
        {
            "id": "task",
            "type": "task",
            "position": {"x": 20, "y": 20},
            "parameters": {"config": config, "model_release": parameters},
        },
        {
            "id": "goal",
            "type": "goal",
            "position": {"x": 20, "y": 280},
            "parameters": {"text": config["instruction"]},
        },
        policy,
        {
            "id": "simulate",
            "type": "rollout",
            "position": {"x": 680, "y": 100},
            "parameters": {"steps": steps, "seeds": [200000] if seeds is None else seeds},
        },
        {
            "id": "inspect",
            "type": "report",
            "position": {"x": 1000, "y": 100},
            "parameters": {},
        },
    ]
    edges = [
        {
            "id": f"{a}-{port}-{b}",
            "source": a,
            "target": b,
            "source_port": port,
            "target_port": port,
        }
        for a, port, b in [
            ("task", "task", "simulate"),
            ("goal", "goal", "policy"),
            ("policy", "policy", "simulate"),
            ("simulate", "run", "inspect"),
        ]
    ]
    graph = {
        "schema": "robogogogo-workflow-v1",
        "name": inspected["model_id"],
        "nodes": nodes,
        "edges": edges,
    }
    return graph
