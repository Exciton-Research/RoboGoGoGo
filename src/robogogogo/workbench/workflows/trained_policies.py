"""Discover completed local training artifacts without importing a training stack."""

import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from .graph import validate_graph
from .model_releases import compose_import

LIMIT = 2_000_000


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def read(path):
    path = Path(path)
    if path.stat().st_size > LIMIT:
        raise ValueError("Training metadata exceeds 2 MB")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("Expected a training metadata object")
    return value


def checked_file(root, name, expected):
    relative = Path(name)
    path = root / relative
    if relative.is_absolute() or ".." in relative.parts or path.is_symlink():
        raise ValueError("Training artifact path is invalid")
    if not path.resolve().is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("Training artifact is missing")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError("Training artifact changed after evaluation")
    return path


def discover_release(folder):
    """Read bounded verified metadata for browsing, without reading multi-GB weights.

    Opening a local training workflow does not execute it. The release-download
    stage and policy worker still verify the full inventory before execution.
    """
    from importlib.metadata import version

    from robogogogo_sdk.model_releases import inventory, supported_binding

    folder = Path(folder).resolve()
    manifest = read(folder / "release.json")
    files = inventory(manifest)
    total = 0
    for name, entry in files.items():
        path = folder / name
        if (
            not path.resolve().is_relative_to(folder)
            or not path.is_file()
            or path.stat().st_size != entry["bytes"]
        ):
            raise ValueError("Saved model release has a missing or resized file")
        total += entry["bytes"]
    if total > 100e9:
        raise ValueError("Saved model release exceeds the 100 GB execution budget")

    def metadata(name):
        file = checked_file(folder, name, files[name]["sha256"])
        return read(file)

    binding, descriptor = metadata("workbench.json"), metadata("external-checkpoint.json")
    supported = supported_binding(
        binding, descriptor, files, platform_version=version("robogogogo")
    )
    return {
        "source": "local",
        "checkpoint": str(folder),
        "revision": None,
        "release_sha256": hashlib.sha256((folder / "release.json").read_bytes()).hexdigest(),
        "max_gb": max(2, total / 1e9 + 0.01),
        "model_id": manifest["model_id"],
        "version": manifest["version"],
        "supported": supported,
        "binding": binding,
        "definition": metadata("environment.json") if supported else None,
        "provenance": metadata("provenance.json"),
        "evidence": metadata("results/evaluation.json"),
        "reason": None if supported else binding.get("reason", "No compatible runtime binding"),
    }


class TrainedPolicies:
    def __init__(self, workspace, *, checkout=None, training_roots=None):
        self.workspace = Path(workspace).resolve()
        candidate = Path(checkout) if checkout else Path(__file__).resolve().parents[4]
        checkout = candidate if (candidate / "scripts/setup-workbench.sh").is_file() else None
        self.training_roots = [self.workspace / "training"]
        self.release_roots = [self.workspace / "models/local"]
        if checkout:
            self.training_roots.append(checkout.parent / "roboagent/runs")
            self.release_roots.append(checkout.parent / "robopolicy/runs/releases")
        self.training_roots.extend(
            Path(p).expanduser().resolve()
            for p in (
                training_roots
                if training_roots is not None
                else filter(None, os.environ.get("ROBOGOGOGO_TRAINING_ROOTS", "").split(os.pathsep))
            )
        )

    def _round(self, path):
        report = read(path)
        if report.get("status") != "completed":
            return []
        if report.get("schema") != "roboagent-round-report-v1":
            return []
        if fingerprint({k: v for k, v in report.items() if k != "report_sha256"}) != report.get(
            "report_sha256"
        ):
            raise ValueError("Completed training report fingerprint changed")
        root = path.parent.resolve()
        plan = read(root / "plan.json")
        if fingerprint({k: v for k, v in plan.items() if k != "plan_sha256"}) != report.get(
            "plan_sha256"
        ):
            raise ValueError("Training plan fingerprint changed")
        models = []
        for candidate in report["decision"]["candidates"]:
            key = candidate["id"]
            if not re.fullmatch(r"candidate-[0-9]{2}", key):
                raise ValueError("Invalid training candidate identity")
            artifact = Path(candidate["artifact"]).resolve()
            if not artifact.is_relative_to(root):
                raise ValueError("Candidate artifact escaped its training run")
            receipt = report["stages"][key + "-train"]["artifacts"][str(artifact)]
            checked_file(
                artifact,
                "external-checkpoint.json",
                receipt["files"]["external-checkpoint.json"]["sha256"],
            )
            metadata = read(artifact / "external-checkpoint.json")
            if (
                metadata.get("backend") != "robomimic"
                or metadata.get("format") != "robomimic-native"
            ):
                continue
            if metadata["checkpoint_sha256"] != candidate["checkpoint_sha256"]:
                raise ValueError("Candidate checkpoint differs from its completed evaluation")
            checked_file(artifact, metadata["checkpoint"], metadata["checkpoint_sha256"])
            definition_path = checked_file(
                artifact, metadata["environment"], metadata["environment_sha256"]
            )
            definition = read(definition_path)
            task = definition["env_metadata"]["env_name"]
            python = Path(plan["backend_python"])
            models.append(
                {
                    "id": fingerprint(
                        {
                            "checkpoint": metadata["checkpoint_sha256"],
                            "environment": metadata["environment_sha256"],
                        }
                    ),
                    "name": f"{task} · trained candidate {key.removeprefix('candidate-')}",
                    "task": task,
                    "robots": definition["env_metadata"]["env_kwargs"]["robots"],
                    "origin": "RoboAgent",
                    "run": root.name,
                    "seed": candidate["seed"],
                    "updates": plan["steps"],
                    "successes": candidate["decision"]["candidate_successes"],
                    "trials": candidate["decision"]["paired_trials"],
                    "selected": report["decision"]["retained"] == key,
                    "ready": python.is_file() and os.access(python, os.X_OK),
                    "reason": None
                    if python.is_file() and os.access(python, os.X_OK)
                    else "The training runtime is unavailable on this server.",
                    "modified": path.stat().st_mtime,
                    "_artifact": str(artifact),
                    "_python": str(python),
                }
            )
        return models

    def scan(self):
        found, warnings = {}, []
        for root in dict.fromkeys(self.training_roots):
            for path in sorted(root.glob("*/report.json"))[:200]:
                try:
                    for item in self._round(path):
                        found.setdefault(item["id"], item)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    warnings.append(f"{path.parent.name}: {error}")
        for root in self.release_roots:
            for path in sorted(root.glob("*/*/release.json"))[:200]:
                try:
                    value = discover_release(path.parent)
                    if value["provenance"].get("training_seed") is None:
                        continue
                    key = fingerprint({"release": value["release_sha256"]})
                    found.setdefault(
                        key,
                        {
                            "id": key,
                            "name": value["model_id"],
                            "task": value["binding"].get("task", "Native task"),
                            "robots": value["binding"].get("robots", []),
                            "origin": "RoboPolicy",
                            "run": value["version"],
                            "seed": value["provenance"]["training_seed"],
                            "updates": None,
                            "interaction_steps": value["provenance"].get("training_steps")
                            if value["provenance"].get("learning_method") == "online-rl"
                            else None,
                            "successes": value["evidence"].get("metrics", {}).get("successes"),
                            "trials": value["evidence"].get("metrics", {}).get("trials"),
                            "selected": None,
                            "ready": value["supported"],
                            "reason": value["reason"],
                            "modified": path.stat().st_mtime,
                            "_release": str(path.parent),
                        },
                    )
                except (OSError, ValueError, KeyError, TypeError) as error:
                    warnings.append(f"{path.parent.parent.name}: {error}")
        return sorted(
            found.values(),
            key=lambda v: (v["origin"] != "RoboAgent", -v["modified"], v["name"]),
        ), warnings

    def list(self):
        models, warnings = self.scan()
        return {
            "models": [{k: v for k, v in item.items() if not k.startswith("_")} for item in models],
            "warnings": warnings,
        }

    def workflow(self, identity):
        if not re.fullmatch(r"[a-f0-9]{64}", identity):
            raise KeyError(identity)
        models, _ = self.scan()
        item = next((m for m in models if m["id"] == identity), None)
        if item is None:
            raise KeyError("This saved policy is no longer available. Refresh the model library.")
        if not item["ready"]:
            raise ValueError(item["reason"])
        if "_release" in item:
            result = compose_import(self.workspace, discover_release(item["_release"]))
            graph = result["graph"]
        else:
            folder = self.workspace / "trained-policies"
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=folder) as temporary:
                output = Path(temporary) / "workflow.json"
                result = subprocess.run(
                    [
                        item["_python"],
                        "-m",
                        "robopolicy",
                        "upstream",
                        "export-workflow",
                        "--artifact",
                        item["_artifact"],
                        "--output",
                        str(output),
                        "--python",
                        item["_python"],
                        "--seeds",
                        "510000",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
                )
                if result.returncode:
                    raise ValueError(
                        "The trained policy could not be opened. Check that its RoboPolicy runtime is available."
                    )
                graph = read(output)
        graph["name"] = item["name"]
        validate_graph(graph)
        return {"graph": graph, "model": {k: v for k, v in item.items() if not k.startswith("_")}}
