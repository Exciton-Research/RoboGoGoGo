"""Lightweight native dataset contracts shared by generators, learners and executors.

The existing robopolicy-dataset-v1 format and contract hashes remain unchanged.
Reading metadata never imports a simulator, application, NumPy or a model runtime.
"""

import hashlib
import json
import re
from pathlib import Path, PurePosixPath


def canonical_contract(spec):
    """Goal and budget may vary within the declared finite ColorReach task family."""
    config = spec["config"]
    kwargs = dict(config.get("kwargs", {}))
    kwargs.pop("max_steps", None)
    if config["task"] == "robogogogo.environments.color_reach:RoboGoGoGoColorReach-v0":
        kwargs.pop("target_color", None)
    return {
        "backend": config["backend"],
        "task": config["task"],
        "robots": config["robots"],
        "control_hz": config["control_hz"],
        "kwargs": kwargs,
        "state_names": spec["state_names"],
        "action_names": spec["action_names"],
        "action_low": spec["action_low"],
        "action_high": spec["action_high"],
        "action_semantics": spec["action_semantics"],
        "camera_shapes": spec["camera_shapes"],
        "model_sha256": spec.get("task_metadata", {}).get("model_sha256"),
    }


def contract_hash(contract):
    return hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _relative_parts(name):
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("Dataset files require safe relative paths")
    pure = PurePosixPath(name)
    if pure.is_absolute() or any(part in ("..", ".") for part in name.split("/")):
        raise ValueError("Dataset files require safe relative paths")
    if any(not part for part in name.split("/")):
        raise ValueError("Dataset files require safe relative paths")
    return pure.parts


def relative_dataset_file(root, name):
    parts = _relative_parts(name)
    root = Path(root).resolve()
    path = root.joinpath(*parts)
    if path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError("Dataset file escapes its root or is a symlink")
    return path


def validate_dataset_manifest(value):
    if not isinstance(value, dict) or value.get("schema") != "robopolicy-dataset-v1":
        raise ValueError("Expected robopolicy-dataset-v1")
    if value.get("complete") is not True:
        raise ValueError("Dataset generation is incomplete")
    contract = value.get("contract")
    if not isinstance(contract, dict) or contract_hash(contract) != value.get("contract_sha256"):
        raise ValueError("Dataset contract hash differs")
    if not isinstance(value.get("camera"), str) or value["camera"] not in contract.get(
        "camera_shapes", {}
    ):
        raise ValueError("Dataset camera is missing from the observation contract")
    rows = value.get("episodes")
    if not isinstance(rows, list) or not 2 <= len(rows) <= 1000000:
        raise ValueError("Dataset needs 2–1000000 indexed episodes")
    paths, seeds = set(), {"train": set(), "validation": set()}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid episode metadata")
        name, split, seed = row.get("path"), row.get("split"), row.get("layout_seed")
        _relative_parts(name)
        if name in paths:
            raise ValueError("Dataset episode paths must be distinct")
        paths.add(name)
        if split not in seeds or type(seed) is not int or seed < 0:
            raise ValueError("Episodes need a train/validation split and nonnegative layout seed")
        seeds[split].add(seed)
        if not isinstance(row.get("sha256"), str) or not re.fullmatch(
            "[a-f0-9]{64}", row["sha256"]
        ):
            raise ValueError("Episodes need a SHA-256 digest")
        if type(row.get("steps")) is not int or row["steps"] < 1:
            raise ValueError("Episode step counts must be positive integers")
        if row.get("success") is not None and type(row["success"]) is not bool:
            raise ValueError("Episode success must be boolean or unknown")
        if not isinstance(row.get("instruction"), str) or not row["instruction"].strip():
            raise ValueError("Episodes need a nonempty instruction")
    if not all(seeds.values()) or seeds["train"] & seeds["validation"]:
        raise ValueError("Train/validation layout seeds must be nonempty and disjoint")
    return value


def read_dataset_manifest(path):
    path = Path(path)
    path = path / "dataset.json" if path.is_dir() else path
    if path.stat().st_size > 8_000_000:
        raise ValueError("Dataset metadata exceeds 8 MB")
    return validate_dataset_manifest(json.loads(path.read_text()))
