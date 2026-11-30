"""Inspect and fetch data-only model bundles without installing a training stack."""

import argparse
import hashlib
import json
import math
import re
import shutil
import tempfile
import urllib.parse
import urllib.request
from importlib.metadata import version
from pathlib import Path, PurePosixPath

from .policy_imports import read_json_url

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
                and path.suffix not in {".json", ".safetensors", ".md", ".txt", ".mp4"}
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


def validate_source(value, *, pinned=False):
    source, checkpoint = value.get("source"), value.get("checkpoint")
    if (
        source not in {"local", "huggingface"}
        or not isinstance(checkpoint, str)
        or not checkpoint.strip()
    ):
        raise ValueError("Choose a local release directory or public Hugging Face owner/model")
    if source == "huggingface":
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", checkpoint):
            raise ValueError("Use a Hugging Face owner/model ID")
        pattern = r"[a-f0-9]{40}" if pinned else r"[\w.-]{1,80}"
        if not re.fullmatch(pattern, value.get("revision") or "main"):
            raise ValueError(
                "Use an immutable Hub commit SHA" if pinned else "Invalid Hub revision"
            )
    if pinned and not re.fullmatch(r"[a-f0-9]{64}", value.get("release_sha256", "")):
        raise ValueError("Inspect the release first to pin its manifest hash")
    max_gb = value.get("max_gb", 2)
    if type(max_gb) not in (int, float) or not math.isfinite(max_gb) or not 0 < max_gb <= 100:
        raise ValueError("Choose a positive download budget up to 100 GB")


def inspect_release(value):
    validate_source(value)
    result = {k: value[k] for k in ("source", "checkpoint")}
    if value["source"] == "local":
        folder = Path(value["checkpoint"]).expanduser().resolve()
        release = verify(folder)
        manifest = (folder / "release.json").read_bytes()
        result.update(checkpoint=str(folder), revision=None)

        def metadata(name):
            if release["files"][name]["bytes"] > MAX_METADATA:
                raise ValueError("Release metadata exceeds 8 MB")
            return json.loads((folder / name).read_text())
    else:
        repo = value["checkpoint"]
        revision = value.get("revision") or "main"
        info = read_json_url(
            f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"
        )
        commit = info.get("sha", "")
        if not re.fullmatch(r"[a-f0-9]{40}", commit):
            raise ValueError("Hub did not return an immutable commit SHA")
        base = f"https://huggingface.co/{repo}/resolve/{commit}/"
        manifest = _read(base + "release.json", MAX_METADATA)
        release = json.loads(manifest)
        files = inventory(release)
        remote = {f["rfilename"]: f.get("size") for f in info.get("siblings", [])}
        if any(remote.get(name) != entry["bytes"] for name, entry in files.items()):
            raise ValueError("Hub file sizes differ from the release inventory")
        result.update(revision=commit)

        def metadata(name):
            entry = files[name]
            if entry["bytes"] > MAX_METADATA:
                raise ValueError("Release metadata exceeds 8 MB")
            raw = _read(base + urllib.parse.quote(name), entry["bytes"])
            if len(raw) != entry["bytes"] or hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError(f"Release metadata checksum changed: {name}")
            return json.loads(raw)

    files = inventory(release)
    total = len(manifest) + sum(e["bytes"] for e in files.values())
    max_gb = value.get("max_gb", 2)
    if total > max_gb * 1_000_000_000:
        raise ValueError("Release exceeds the selected download budget")
    binding, descriptor = metadata("workbench.json"), metadata("external-checkpoint.json")
    minimum = binding.get("minimum_robogogogo", "0.18.0")
    version_supported = bool(re.fullmatch(r"\d+\.\d+\.\d+", minimum)) and (
        tuple(map(int, minimum.split("."))) <= tuple(map(int, version("robogogogo").split(".")))
    )
    supported = (
        version_supported
        and binding.get("status") == "supported"
        and binding.get("adapter") == "robomimic"
        and descriptor.get("format") == "robomimic-safetensors"
        and binding.get("runtime_versions")
        == {"robomimic": "0.5.0", "robosuite": "1.5.1", "mujoco": "3.3.7"}
    )
    definition = None
    if supported:
        if (
            binding.get("environment") != "environment.json"
            or descriptor.get("environment") != "environment.json"
            or binding.get("environment_sha256") != files["environment.json"]["sha256"]
            or descriptor.get("environment_sha256") != binding["environment_sha256"]
            or descriptor.get("checkpoint") != "model.safetensors"
            or descriptor.get("checkpoint_sha256") != files["model.safetensors"]["sha256"]
        ):
            raise ValueError("Simulation binding differs from the verified model files")
        definition = metadata("environment.json")
    return {
        **result,
        "release_sha256": hashlib.sha256(manifest).hexdigest(),
        "max_gb": max_gb,
        "model_id": release["model_id"],
        "version": release["version"],
        "license": release.get("license"),
        "bytes": total,
        "supported": supported,
        "binding": binding,
        "definition": definition,
        "provenance": metadata("provenance.json"),
        "evidence": metadata("results/evaluation.json"),
        "reason": None
        if supported
        else binding.get("reason", "No supported native simulation adapter for this release"),
    }


def _read(url, limit):
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Remote file exceeds its declared byte budget")
    return data


def cache_folder(root, value):
    key = hashlib.sha256(
        json.dumps(
            {k: value.get(k) for k in ("source", "checkpoint", "revision", "release_sha256")},
            sort_keys=True,
        ).encode()
    ).hexdigest()
    return Path(root) / "models/releases" / key


def fetch_release(root, value):
    validate_source(value, pinned=True)
    target = cache_folder(root, value)
    if target.exists():
        verify(target, value["release_sha256"])
        print("[release] Verified cached model", flush=True)
        return target
    inspected = inspect_release(value)
    if inspected["release_sha256"] != value["release_sha256"]:
        raise ValueError("Release changed after inspection; inspect it again")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".download-", dir=target.parent) as temporary:
        temporary = Path(temporary)
        if value["source"] == "local":
            source = Path(inspected["checkpoint"])
            release = verify(source, value["release_sha256"])
            for name in ("release.json", *release["files"]):
                destination = temporary / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / name, destination)
        else:
            base = f"https://huggingface.co/{value['checkpoint']}/resolve/{value['revision']}/"
            raw = _read(base + "release.json", MAX_METADATA)
            (temporary / "release.json").write_bytes(raw)
            release = json.loads(raw)
            # Recheck the manifest before using its paths or declared byte limits.
            if hashlib.sha256(raw).hexdigest() != value["release_sha256"]:
                raise ValueError("Release manifest changed")
            files = inventory(release)
            completed = 0
            for name, entry in files.items():
                destination = temporary / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                count = 0
                print(f"[release] Downloading {name} ({entry['bytes']} bytes)", flush=True)
                with (
                    urllib.request.urlopen(base + urllib.parse.quote(name), timeout=60) as response,
                    destination.open("xb") as stream,
                ):
                    while chunk := response.read(1_048_576):
                        count += len(chunk)
                        if count > entry["bytes"]:
                            raise ValueError(f"Download exceeds declared size: {name}")
                        stream.write(chunk)
                        print(
                            f"[release] {completed + count}/{inspected['bytes']} bytes", flush=True
                        )
                completed += count
        verify(temporary, value["release_sha256"])
        temporary.rename(target)
    return target


def build_import(root, value):
    inspected = inspect_release(value)
    parameters = {
        k: inspected[k] for k in ("source", "checkpoint", "revision", "release_sha256", "max_gb")
    }
    parameters["kind"] = "release"
    policy = {
        "id": "policy",
        "type": "policy",
        "position": {"x": 350, "y": 250},
        "parameters": parameters,
    }
    download = {
        "schema": "robogogogo-workflow-v1",
        "name": f"Download {inspected['model_id']}"[:120],
        "nodes": [policy],
        "edges": [],
    }
    graph = None
    if inspected["supported"]:
        definition = inspected["definition"]
        kwargs = definition["env_metadata"]["env_kwargs"]
        folder = cache_folder(root, parameters)
        config = {
            "backend": "gymnasium",
            "task": "robogogogo.environments.robomimic:RoboGoGoGoRobomimic-v0",
            "instruction": definition["instruction"],
            "robots": kwargs["robots"],
            "control_hz": kwargs["control_freq"],
            "max_steps": 400,
            "cameras": [],
            "camera_size": [256, 256],
            "kwargs": {
                "definition": str(folder / "environment.json"),
                "definition_sha256": inspected["binding"]["environment_sha256"],
                "state_keys": ["state"],
                "image_keys": {
                    "scene": "rgb",
                    **{key: key for key in definition["observation_modalities"].get("rgb", [])},
                },
                "success_key": "success",
                "max_steps": 400,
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
                "parameters": {"steps": 400, "seeds": [200000]},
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
    return {"release": inspected, "graph": graph, "download_graph": download}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    print(fetch_release(args.workspace, json.loads(args.request.read_text())), flush=True)
