"""Validate portable, data-only packages before installation or execution."""

import hashlib
import json
import re
from importlib.resources import files
from pathlib import Path, PurePosixPath

from jsonschema import Draft202012Validator

SCHEMA = "robogogogo-package-v1"
MAX_JSON_BYTES = 8_000_000
SUFFIXES = {
    ".json",
    ".md",
    ".txt",
    ".safetensors",
    ".npz",
    ".npy",
    ".png",
    ".jpg",
    ".jpeg",
    ".mp4",
    ".urdf",
    ".xml",
    ".obj",
    ".stl",
    ".mtl",
    ".glb",
    ".gltf",
    ".usd",
    ".usda",
    ".usdc",
    ".yaml",
    ".yml",
    ".parquet",
}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path, *, max_bytes=MAX_JSON_BYTES):
    path = Path(path)
    if path.stat().st_size > max_bytes:
        raise ValueError(f"Package JSON exceeds {max_bytes // 1_000_000} MB")

    def reject_constant(value):
        raise ValueError(f"Nonfinite JSON value: {value}")

    return json.loads(path.read_text(), parse_constant=reject_constant)


def relative_file(root, name):
    if not isinstance(name, str):
        raise ValueError("Package paths must be strings")
    path = PurePosixPath(name)
    if (
        not path.parts
        or path.is_absolute()
        or "\\" in name
        or path.as_posix() != name
        or any(part.startswith(".") for part in path.parts)
    ):
        raise ValueError("Use relative package paths without hidden files or traversal")
    root = Path(root).resolve()
    target = root / name
    if not target.resolve().is_relative_to(root) or target.is_symlink():
        raise ValueError("Package path escapes its root or is a symlink")
    return target


def manifest_schema():
    return json.loads(files("robogogogo_sdk").joinpath("schemas/package-v1.json").read_text())


def entry_schema(kind):
    """Return the package-v1 entry contract for editors and external publishers."""
    if kind == "settings":
        return json.loads(files("robogogogo_sdk").joinpath("schemas/settings-v1.json").read_text())
    if kind not in {"environment", "policy", "pipeline", "workflow"}:
        raise ValueError("Unknown content package kind")
    schema = json.loads(files("robogogogo_sdk").joinpath("schemas/content-v1.json").read_text())
    return {**schema, "$ref": f"#/$defs/{kind}"}


def data_formats():
    """Shared user-facing format and storage reference; no workspace access."""
    return json.loads(files("robogogogo_sdk").joinpath("schemas/formats-v1.json").read_text())


def validate_manifest(manifest, *, platform_version=None):
    errors = sorted(
        Draft202012Validator(manifest_schema()).iter_errors(manifest), key=lambda e: str(e.path)
    )
    if errors:
        raise ValueError(f"Invalid package manifest: {errors[0].message}")
    identities = [item["id"] for item in manifest["dependencies"]]
    if len(identities) != len(set(identities)) or manifest["id"] in identities:
        raise ValueError("Dependencies must be distinct and cannot reference the package itself")
    if manifest["entry"] not in manifest["files"] or not manifest["entry"].endswith(".json"):
        raise ValueError("Package entry must be an inventoried JSON document")
    if platform_version is not None:

        def version(value):
            if not re.fullmatch(r"\d+\.\d+\.\d+", value):
                raise ValueError("Platform versions must use major.minor.patch")
            return tuple(map(int, value.split(".")))

        minimum, maximum = manifest["platform"]["min"], manifest["platform"]["max_exclusive"]
        if not version(minimum) <= version(platform_version) < version(maximum):
            raise ValueError("Package is incompatible with this platform version")
    return manifest


def portable_json(value):
    if isinstance(value, dict):
        for child in value.values():
            portable_json(child)
    elif isinstance(value, list):
        for child in value:
            portable_json(child)
    elif isinstance(value, str) and (
        value.startswith(("/", "~/", "file://")) or re.match(r"^[A-Za-z]:[\\/]", value)
    ):
        raise ValueError("Portable packages cannot contain machine-specific filesystem paths")


def portable_tokenizer(value):
    """Vocabulary and merge strings are text data, including literal slashes."""
    if not isinstance(value, dict) or not isinstance(value.get("model"), dict):
        raise ValueError("Tokenizer JSON needs a model object")
    model = value["model"]
    if model.get("type") not in {"BPE", "Unigram", "WordPiece", "WordLevel"} or not isinstance(
        model.get("vocab"), (dict, list)
    ):
        raise ValueError("Tokenizer JSON needs a supported vocabulary")
    portable_json({k: v for k, v in model.items() if k not in {"vocab", "merges"}})
    added = value.get("added_tokens", [])
    if not isinstance(added, list) or not all(isinstance(v, dict) for v in added):
        raise ValueError("Invalid tokenizer added_tokens")
    portable_json([{k: v for k, v in token.items() if k != "content"} for token in added])
    portable_json({k: v for k, v in value.items() if k not in {"model", "added_tokens"}})


def verify_package(root, *, expected=None, platform_version=None):
    root = Path(root).resolve()
    manifest_file = relative_file(root, "package.json")
    manifest = validate_manifest(read_json(manifest_file), platform_version=platform_version)
    if expected is not None and sha256(manifest_file) != expected:
        raise ValueError("Package manifest checksum changed")
    for name, identity in manifest["files"].items():
        path = relative_file(root, name)
        if name == "package.json" or (
            path.name not in {"LICENSE", "NOTICE"} and path.suffix not in SUFFIXES
        ):
            raise ValueError("Content packages must contain data-only files")
        if (
            not path.is_file()
            or path.stat().st_size != identity["bytes"]
            or sha256(path) != identity["sha256"]
        ):
            raise ValueError(f"Package file checksum changed: {name}")
        if path.suffix == ".json":
            if path.name == "tokenizer.json" and name != manifest["entry"]:
                # HF fast tokenizers include large literal vocabularies. Package
                # manifests, entries and ordinary JSON retain the 8 MB limit.
                portable_tokenizer(read_json(path, max_bytes=64_000_000))
            else:
                portable_json(read_json(path))
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() or path.is_symlink()
    }
    if actual != {"package.json", *manifest["files"]}:
        raise ValueError("Package contains unlisted files; export only the declared inventory")
    entry = read_json(root / manifest["entry"])
    errors = list(Draft202012Validator(entry_schema(manifest["kind"])).iter_errors(entry))
    if errors:
        if manifest["kind"] == "settings":
            raise ValueError("Settings packages may contain only portable execution defaults")
        raise ValueError(f"Invalid {manifest['kind']} package entry: {errors[0].message}")
    return manifest
