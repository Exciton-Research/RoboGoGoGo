"""Metadata-only checkpoint inspection and portable, explicit policy workflows."""

import copy
import json
import re
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from ..checkpoint_files import PROCESSORS, local_processors, validate_processors
from .graph import presets, task_config, templates, validate_graph
from .models import RECIPES, model_config, recipe, validate_pair


def read_json_url(url):
    request = urllib.request.Request(url, headers={"User-Agent": "robogogogo-policy-inspector"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = response.read(4_000_001)
    except (urllib.error.URLError, TimeoutError) as error:
        raise ValueError(f"Could not inspect public checkpoint metadata: {error}") from error
    if len(payload) > 4_000_000:
        raise ValueError("Checkpoint metadata exceeds 4 MB")
    try:
        return json.loads(payload)
    except (ValueError, UnicodeError) as error:
        raise ValueError("Checkpoint metadata is not JSON") from error


def checkpoint_metadata(value):
    source, path = value.get("source", "huggingface"), value.get("checkpoint", "")
    if not isinstance(path, str) or not path.strip():
        raise ValueError("Enter a checkpoint directory or Hugging Face owner/model ID")
    if source == "local":
        folder = Path(path).expanduser().resolve()
        if not (folder / "config.json").is_file():
            raise ValueError("Select the snapshot directory containing config.json")
        if (folder / "config.json").stat().st_size > 4_000_000:
            raise ValueError("Checkpoint config exceeds 4 MB")
        config = json.loads((folder / "config.json").read_text())
        return dict(
            source=source,
            checkpoint=str(folder),
            revision=None,
            files=sorted(
                {p.name for p in folder.iterdir() if p.is_file()}
                | {p.relative_to(folder).as_posix() for p in folder.rglob("*.safetensors")}
            ),
            config=config,
        )
    if source != "huggingface" or not re.fullmatch(r"[\w.-]+/[\w.-]+", path):
        raise ValueError("Use a Hugging Face owner/model ID or choose a local directory")
    revision = value.get("revision") or "main"
    if not isinstance(revision, str) or not re.fullmatch(r"[\w.-]{1,80}", revision):
        raise ValueError("Use a revision name or commit SHA")
    info = read_json_url(f"https://huggingface.co/api/models/{path}/revision/{revision}")
    commit = info.get("sha")
    if not isinstance(commit, str) or not re.fullmatch(r"[a-f0-9]{40}", commit):
        raise ValueError("The Hub did not return an immutable checkpoint commit")
    files = [f["rfilename"] for f in info.get("siblings", [])]
    if "config.json" not in files:
        raise ValueError("Checkpoint has no root config.json; choose its exported policy directory")
    config = read_json_url(f"https://huggingface.co/{path}/resolve/{commit}/config.json")
    return dict(source=source, checkpoint=path, revision=commit, files=files, config=config)


def inspect_checkpoint(value):
    if not isinstance(value, dict):
        raise ValueError("Provide checkpoint source and adapter profile")
    metadata = checkpoint_metadata(value)
    config, filenames = metadata["config"], metadata["files"]
    if not isinstance(config, dict):
        raise ValueError("config.json must be a JSON object")
    profile = value.get("profile")
    architecture = (
        config.get("model_type") if config.get("model_type") == "openvla" else config.get("type")
    )
    if profile == "lerobot-contract":
        if architecture != "act":
            raise ValueError(
                "The managed training-contract adapter currently supports ACT. For native LIBERO SmolVLA or π0.5 choose its declared profile; other architectures need a model-process adapter with their own dependencies."
            )
        contract = value.get("contract")
        if (
            not isinstance(contract, dict)
            or not isinstance(contract.get("dataset_contract"), dict)
            or not isinstance(contract.get("camera_keys"), dict)
        ):
            raise ValueError("Import robogogogo.json from the checkpoint's training dataset")
        native = contract["dataset_contract"]
        for key in (
            "state_names",
            "action_names",
            "action_semantics",
            "camera_shapes",
            "control_hz",
        ):
            if key not in native:
                raise ValueError(f"Training dataset contract is missing {key}")
        inputs, outputs = config.get("input_features", {}), config.get("output_features", {})
        expected = {"observation.state": [len(native["state_names"])]}
        for name, key in contract["camera_keys"].items():
            shape = native["camera_shapes"].get(name)
            if not isinstance(shape, list) or len(shape) != 3:
                raise ValueError("Training camera mapping is invalid")
            expected[f"observation.images.{key}"] = [3, *shape[:2]]
        if not inputs or any(
            key not in expected or feature.get("shape") != expected[key]
            for key, feature in inputs.items()
        ):
            raise ValueError("Checkpoint inputs differ from the training dataset contract")
        if outputs.get("action", {}).get("shape") != [len(native["action_names"])]:
            raise ValueError(
                "Checkpoint action dimensions differ from the training dataset contract"
            )
        compatible = []
        profile_name = f"LeRobot {architecture} · explicit training dataset contract"
    else:
        item = next((r for r in RECIPES if r["id"] == profile), None)
        if not item or item.get("architecture") == "ufactory-ddpg":
            raise ValueError("Select a supported VLA profile or use the pinned vendor workflow")
        if architecture != item["architecture"]:
            raise ValueError(
                f"Selected profile expects {item['architecture']}; checkpoint declares {architecture}"
            )
        if architecture == "openvla" and item["suite"] not in config.get("norm_stats", {}):
            raise ValueError(
                "OpenVLA checkpoint lacks the selected suite's action normalization statistics"
            )
        compatible = []
        for environment in presets():
            configured = model_config(task_config({"preset": environment["id"]}), item)
            try:
                validate_pair(item, configured)
                compatible.append(dict(id=environment["id"], name=environment["name"]))
            except ValueError:
                pass
        profile_name = item["name"]
    if not any(name.endswith(".safetensors") for name in filenames):
        raise ValueError("Checkpoint must contain safetensors weights")
    if architecture != "openvla":
        if "model.safetensors" not in filenames:
            raise ValueError("This LeRobot adapter requires a root model.safetensors file")
        for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
            if name not in filenames:
                raise ValueError(f"Checkpoint is missing saved normalization/processor file {name}")
    processors, references = {}, []
    if architecture != "openvla":
        if metadata["source"] == "local":
            processors = local_processors(metadata["checkpoint"])
        else:
            processors = {
                name: read_json_url(
                    f"https://huggingface.co/{metadata['checkpoint']}/resolve/{metadata['revision']}/{name}"
                )
                for name in PROCESSORS
            }
        references = validate_processors(processors, filenames)
    return dict(
        **metadata,
        processor_state_files=references,
        architecture=architecture,
        profile=profile,
        profile_name=profile_name,
        compatible_environments=compatible,
        input_features=config.get("input_features"),
        output_features=config.get("output_features"),
        normalization="OpenVLA suite action statistics"
        if architecture == "openvla"
        else "Saved processors and referenced state files are present; execution validates tensor contents",
        status="unverified",
        warning="Metadata inspection checks the declared interface. It does not establish task performance, training embodiment or action units. No model weights or repository code were loaded.",
    )


def build_import(value):
    metadata = inspect_checkpoint(value)
    parameters = value.get("environment")
    if parameters is None and metadata["compatible_environments"]:
        parameters = {"preset": metadata["compatible_environments"][0]["id"]}
    if not isinstance(parameters, dict):
        raise ValueError("Select an environment or import its TaskConfig JSON")
    config = task_config(parameters)
    device = value.get("device", "cpu")
    if device not in ("cpu", "cuda"):
        raise ValueError("Choose CPU or CUDA inference")
    if metadata["profile"] == "lerobot-contract":
        graph = copy.deepcopy(next(t["graph"] for t in templates() if t["id"] == "policy"))
        node = next(n for n in graph["nodes"] if n["type"] == "policy")
        # Pin remote weights before any inference, keeping the portable contract inline.
        node["parameters"] = dict(
            kind="lerobot",
            checkpoint=metadata["checkpoint"],
            revision=metadata["revision"],
            contract=value["contract"],
            device=device,
        )
    else:
        item = recipe({"recipe": metadata["profile"]})
        config = model_config(config, item)
        validate_pair(item, config)
        graph = copy.deepcopy(
            next(
                t["graph"]
                for t in templates()
                if t["id"]
                == (
                    "vla"
                    if metadata["profile"] == "openvla-libero-spatial"
                    else metadata["profile"]
                )
            )
        )
        model = next(n for n in graph["nodes"] if n["type"] == "model")
        model["parameters"] = dict(recipe=metadata["profile"], device=device)
        model["parameters"].update(
            {"local_path": metadata["checkpoint"]}
            if metadata["source"] == "local"
            else {"repository": metadata["checkpoint"], "revision": metadata["revision"]}
        )
    next(n for n in graph["nodes"] if n["type"] == "task")["parameters"] = {
        "config": config.to_dict()
    }
    goal = value.get("goal", config.instruction)
    next(n for n in graph["nodes"] if n["type"] == "goal")["parameters"]["text"] = goal
    graph["name"] = str(value.get("name") or f"Imported {metadata['architecture']} policy")[:120]
    graph, _ = validate_graph(graph)
    return dict(
        graph=graph,
        checkpoint={
            key: metadata[key]
            for key in ("source", "checkpoint", "revision", "architecture", "profile", "status")
        },
    )


class PolicyImports:
    def __init__(self, root):
        self.root = Path(root) / "policy-imports"
        self.root.mkdir(parents=True, exist_ok=True)

    def create(self, value):
        result = build_import(value)
        return self.save(result, value)

    def save(self, result, value):
        result["id"] = uuid.uuid4().hex
        result["selection"] = value.get("selection")
        temporary = self.root / f"{result['id']}.tmp"
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False))
        temporary.replace(self.root / f"{result['id']}.json")
        return json.loads(json.dumps(result))

    def get(self, identity):
        if not re.fullmatch(r"[a-f0-9]{32}", identity):
            raise KeyError(identity)
        try:
            return json.loads((self.root / f"{identity}.json").read_text())
        except FileNotFoundError:
            raise KeyError(identity) from None
