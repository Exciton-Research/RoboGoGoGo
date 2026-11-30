"""Inspect saved processors and fingerprint local weights without loading a model."""

import hashlib
import json
from pathlib import Path, PurePosixPath

PROCESSORS = ("policy_preprocessor.json", "policy_postprocessor.json")


def validate_processors(processors, filenames):
    """Check saved pipeline structure and referenced files; never deserialize tensors."""
    available = set(filenames)
    references = set()
    for name in PROCESSORS:
        value = processors.get(name)
        if not isinstance(value, dict) or not isinstance(value.get("steps"), list):
            raise ValueError(f"{name} must contain a saved processor steps list")
        for step in value["steps"]:
            if not isinstance(step, dict) or not isinstance(step.get("registry_name"), str):
                raise ValueError(f"{name} contains an invalid processor step")
            reference = step.get("state_file")
            if reference is None:
                continue
            if (
                not isinstance(reference, str)
                or not reference
                or "\\" in reference
                or ":" in reference
                or PurePosixPath(reference).is_absolute()
                or ".." in PurePosixPath(reference).parts
                or not reference.endswith(".safetensors")
            ):
                raise ValueError(f"{name} has an invalid processor state file reference")
            if reference not in available:
                raise ValueError(
                    f"Checkpoint is missing processor state file {reference}, referenced by {name}"
                )
            references.add(reference)
    return sorted(references)


def local_processors(folder):
    folder = Path(folder)
    values = {}
    for name in PROCESSORS:
        path = folder / name
        if not path.is_file():
            raise ValueError(f"Checkpoint is missing saved {name}")
        if path.stat().st_size > 4_000_000:
            raise ValueError(f"Saved processor metadata exceeds 4 MB: {name}")
        values[name] = json.loads(path.read_text())
    filenames = {path.name for path in folder.iterdir() if path.is_file()}
    # Most exports use root files; also allow an explicitly referenced subdirectory.
    for value in values.values():
        steps = value.get("steps") if isinstance(value, dict) else None
        for step in steps if isinstance(steps, list) else []:
            reference = step.get("state_file") if isinstance(step, dict) else None
            if isinstance(reference, str) and (folder / reference).is_file():
                filenames.add(reference)
    validate_processors(values, filenames)
    return values


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint_local_checkpoint(folder):
    folder = Path(folder).expanduser().resolve()
    paths = sorted({*folder.rglob("*.safetensors"), *folder.glob("*.json")})
    if not (folder / "config.json").is_file() or not any(p.suffix == ".safetensors" for p in paths):
        raise ValueError("Local checkpoint needs config.json and safetensors weights")
    return {path.relative_to(folder).as_posix(): file_sha256(path) for path in paths}


def verify_local_checkpoint(folder, expected):
    if not isinstance(expected, dict) or not expected:
        raise ValueError(
            "The original local checkpoint has no recorded file fingerprints. Rerun it before creating a fresh comparison."
        )
    actual = fingerprint_local_checkpoint(folder)
    if actual != expected:
        raise ValueError(
            "The original local checkpoint files changed after the source run. Restore that checkpoint snapshot or rerun it as a new baseline; it cannot be labelled the original policy."
        )


def validate_fingerprints(value):
    import re

    if not isinstance(value, dict) or not 1 <= len(value) <= 2048:
        raise ValueError("Checkpoint fingerprints must be a nonempty file-to-SHA256 mapping")
    for name, digest in value.items():
        if (
            not isinstance(name, str)
            or not name
            or "\\" in name
            or ":" in name
            or PurePosixPath(name).is_absolute()
            or ".." in PurePosixPath(name).parts
            or not isinstance(digest, str)
            or not re.fullmatch(r"[a-f0-9]{64}", digest)
        ):
            raise ValueError("Checkpoint fingerprints require relative filenames and SHA256 values")
    return value
