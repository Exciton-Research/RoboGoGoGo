"""Verify and transfer native generated datasets without installing a learner."""

import hashlib
import json
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path

from robogogogo_sdk.datasets import (
    canonical_contract,
    contract_hash,
    read_dataset_manifest,
    relative_dataset_file,
)

from .episodes import Episode
from .policies import recorded_instruction

MAX_BUNDLE_BYTES = 2_000_000_000


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inspect_dataset(directory):
    directory = Path(directory)
    directory = directory.parent if directory.is_file() else directory
    manifest = read_dataset_manifest(directory)
    splits = {key: dict(episodes=0, successful=0, steps=0) for key in ("train", "validation")}
    environment = None
    privilege = []
    for row in manifest["episodes"]:
        path = relative_dataset_file(directory, row["path"])
        if file_hash(path) != row["sha256"]:
            raise ValueError(f"Episode file changed: {row['path']}")
        episode = Episode(path)
        if contract_hash(canonical_contract(episode.spec.to_dict())) != manifest["contract_sha256"]:
            raise ValueError("Episode observation/action contract differs from dataset")
        if (
            episode.steps != row["steps"]
            or episode.manifest["seed"] != row["layout_seed"]
            or episode.summary()["success"] is not row["success"]
            or recorded_instruction(episode) != row["instruction"]
        ):
            raise ValueError("Episode outcome, seed, steps or instruction differs from its index")
        privilege.append(episode.spec.task_metadata.get("privileged_state"))
        split = splits[row["split"]]
        split["episodes"] += 1
        split["successful"] += row["success"] is True
        split["steps"] += episode.steps
        environment = environment or episode.spec.config.to_dict()
    provenance = manifest.get("source_provenance_sha256")
    if provenance is not None and file_hash(directory / "scenario.json") != provenance:
        raise ValueError("Scenario provenance changed since export")
    resolution = None
    if provenance:
        source = json.loads((directory / "scenario.json").read_text())
        if source.get("resolution") is not None:
            from robogogogo_sdk.scenarios import validate_resolution_lock

            lock = validate_resolution_lock(source["resolution"])
            resolution = dict(
                composition_sha256=lock["composition_sha256"],
                components=lock["components"],
                providers=lock["providers"],
            )
    camera = manifest["camera"]
    shape = manifest["contract"]["camera_shapes"][camera]
    issues = []
    if not all(row["successful"] for row in splits.values()):
        issues.append("Need at least one successful episode in each split")
    if not all(32 <= n <= 256 for n in shape[:2]):
        issues.append("Selected RGB dimensions must be in [32, 256]")
    if not 1 <= len(manifest["contract"]["state_names"]) <= 512:
        issues.append("GoalBC supports 1–512 robot state dimensions")
    if not 1 <= len(manifest["contract"]["action_names"]) <= 128:
        issues.append("GoalBC supports 1–128 action dimensions")
    instructions = {
        " ".join(row["instruction"].casefold().strip().rstrip(".").split())
        for row in manifest["episodes"]
        if row["success"] is True
    }
    if any(len(text) > 1000 for text in instructions):
        issues.append("GoalBC instructions support at most 1000 characters")
    if len({word for text in instructions for word in text.split()}) + 1 > 8192:
        issues.append("GoalBC vocabulary exceeds 8192 tokens")
    train_instructions = {
        row["instruction"].casefold().strip().rstrip(".")
        for row in manifest["episodes"]
        if row["split"] == "train" and row["success"] is True
    }
    if any(
        row["instruction"].casefold().strip().rstrip(".") not in train_instructions
        for row in manifest["episodes"]
        if row["split"] == "validation" and row["success"] is True
    ):
        issues.append("GoalBC validation instructions must be represented in training")
    ready = not issues
    return dict(
        schema="robogogogo-dataset-inspection-v1",
        verified=True,
        dataset_sha256=file_hash(directory / "dataset.json"),
        contract_sha256=manifest["contract_sha256"],
        episodes=len(manifest["episodes"]),
        splits=splits,
        camera=camera,
        camera_shapes=manifest["contract"]["camera_shapes"],
        state_dimensions=len(manifest["contract"]["state_names"]),
        state_uses_privileged_inputs=False
        if all(value is False for value in privilege)
        else True
        if any(value is True for value in privilege)
        else None,
        action_dimensions=len(manifest["contract"]["action_names"]),
        environment=environment,
        goalbc_ready=ready,
        goalbc_issues=issues,
        training_note="GoalBC uses successful episodes and one selected RGB camera. Native failures and all cameras remain in the dataset."
        if ready
        else "; ".join(issues),
        teacher=manifest.get("teacher"),
        scenario_resolution=resolution,
    )


def export_dataset_bundle(directory, output):
    directory, output = Path(directory), Path(output)
    inspect_dataset(directory)
    manifest = read_dataset_manifest(directory)
    names = ["dataset.json", *(row["path"] for row in manifest["episodes"])]
    if manifest.get("source_provenance_sha256"):
        names.append("scenario.json")
    if (
        len(names) > 260
        or sum((directory / name).stat().st_size for name in names) > MAX_BUNDLE_BYTES
    ):
        raise ValueError("Dataset transfer exceeds the 2 GB local bundle limit")
    # Existing episode ZIPs contain compressed PNG/arrays; store them without recompression.
    with output.open("xb") as stream:
        try:
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
                for name in names:
                    archive.write(relative_dataset_file(directory, name), name)
        except BaseException:
            output.unlink(missing_ok=True)
            raise
    return output


def import_dataset_bundle(archive, destination):
    """Copy only inventoried files into a new directory; never execute uploaded code."""
    archive, destination = Path(archive), Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Dataset destination already exists")
    if archive.stat().st_size > MAX_BUNDLE_BYTES:
        raise ValueError("Dataset transfer exceeds the 2 GB local bundle limit")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".dataset-", dir=destination.parent) as tmp:
        temporary = Path(tmp)
        with zipfile.ZipFile(archive) as stream:
            members = stream.infolist()
            if len(members) > 260 or sum(item.file_size for item in members) > MAX_BUNDLE_BYTES:
                raise ValueError("Dataset bundle exceeds 260 files or 2 GB")
            if len({item.filename for item in members}) != len(members):
                raise ValueError("Duplicate dataset bundle member")
            for item in members:
                path = relative_dataset_file(temporary, item.filename)
                if item.is_dir() or stat.S_ISLNK(item.external_attr >> 16) or item.flag_bits & 1:
                    raise ValueError("Dataset bundle must contain ordinary, unencrypted files")
                if item.filename == "dataset.json" and item.file_size > 8_000_000:
                    raise ValueError("Dataset metadata exceeds 8 MB")
                path.parent.mkdir(parents=True, exist_ok=True)
                with stream.open(item) as source, path.open("xb") as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
        manifest = read_dataset_manifest(temporary)
        expected = {"dataset.json", *(row["path"] for row in manifest["episodes"])}
        if manifest.get("source_provenance_sha256"):
            expected.add("scenario.json")
        if {item.filename for item in members} != expected:
            raise ValueError("Dataset bundle has unlisted or missing files")
        result = inspect_dataset(temporary)
        temporary.rename(destination)
    return result
