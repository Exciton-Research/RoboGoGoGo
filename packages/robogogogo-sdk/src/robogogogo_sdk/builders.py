"""Author portable data packages without importing the application or a training framework."""

import json
import shutil
import tempfile
from pathlib import Path

from .model_releases import digest, supported_binding, verify, workflow_graph
from .packages import read_json, sha256, verify_package


def seal(
    root,
    *,
    identity,
    package_version,
    kind,
    name,
    description,
    dependencies=None,
    license="Apache-2.0",
    platform=None,
):
    root = Path(root)
    manifest = {
        "schema": "robogogogo-package-v1",
        "id": identity,
        "version": package_version,
        "kind": kind,
        "name": name,
        "description": description,
        "license": license,
        "platform": platform or {"min": "0.19.0", "max_exclusive": "1.0.0"},
        "entry": "entry.json",
        "dependencies": dependencies or [],
        "files": {
            p.relative_to(root).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)}
            for p in sorted(root.rglob("*"))
            if p.is_file() and p != root / "package.json"
        },
    }
    (root / "package.json").write_text(json.dumps(manifest, indent=2) + "\n")
    verify_package(root)
    return manifest


def from_release(
    release, output, *, identity, package_version="0.1.0", kind="workflow", evaluation=False
):
    if kind not in {"workflow", "environment", "policy"}:
        raise ValueError("Release conversion supports workflow, environment or policy packages")
    if evaluation and kind != "workflow":
        raise ValueError("Evaluation requires a workflow package")
    release, output = Path(release).expanduser().resolve(), Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(release):
        raise ValueError("Choose a new package output outside the immutable release directory")
    native = verify(release)
    binding = read_json(release / "workbench.json")
    descriptor = read_json(release / "external-checkpoint.json")
    if not supported_binding(binding, descriptor, native["files"], platform_version="0.23.0"):
        raise ValueError("This model release has no supported native simulation binding")
    provenance = read_json(release / "provenance.json")
    parameters = {
        "kind": "release",
        "source": "local",
        "checkpoint": "package://self/release",
        "revision": None,
        "release_sha256": digest(release / "release.json"),
        "max_gb": max(
            2,
            (
                sum(f["bytes"] for f in native["files"].values())
                + (release / "release.json").stat().st_size
            )
            / 1_000_000_000,
        ),
    }
    if parameters["max_gb"] > 100:
        raise ValueError("Release exceeds the platform's 100 GB download budget")
    steps, seeds = (280 if binding.get("adapter") == "lerobot-libero" else 400), None
    if evaluation:
        evidence = read_json(release / "results/evaluation.json")
        protocol = evidence.get("protocol", {})
        steps, seeds = protocol.get("step_cap"), protocol.get("seeds")
        if (
            evidence.get("evidence_kind") != "simulation"
            or type(steps) is not int
            or not 1 <= steps <= 10000
            or not isinstance(seeds, list)
            or not 1 <= len(seeds) <= 32
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
            or len(set(seeds)) != len(seeds)
        ):
            raise ValueError(
                "Evaluation requires a bounded simulation protocol with distinct reset seeds"
            )
    graph = workflow_graph(
        {
            "model_id": native["model_id"],
            "definition": read_json(release / "environment.json"),
            "binding": binding,
        },
        parameters,
        "package://self/release/environment.json",
        steps=steps,
        seeds=seeds,
    )
    task = next(n["parameters"] for n in graph["nodes"] if n["type"] == "task")
    if kind == "environment":
        entry = {
            "presets": [
                {
                    "name": native["model_id"],
                    "description": "Native environment from a verified model release",
                    **task,
                }
            ]
        }
    elif kind == "policy":
        entry = {
            "policy": parameters,
            "language_conditioned": provenance.get("language_conditioned"),
            "binding": binding,
        }
    else:
        entry = graph
    # Copy only this explicit inventory. Failed validation never publishes a partial package.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".package-", dir=output.parent) as temporary:
        pending = Path(temporary) / "content"
        (pending / "release").mkdir(parents=True)
        for name in ("release.json", *native["files"]):
            destination = pending / "release" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(release / name, destination)
        verify(pending / "release", parameters["release_sha256"])
        shutil.copy2(pending / "release/LICENSE", pending / "LICENSE")
        (pending / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
        manifest = seal(
            pending,
            identity=identity,
            package_version=package_version,
            kind=kind,
            name=native["model_id"],
            description="Verified native model/environment integration; see bundled model card for its evidence and scope",
            license=native["license"],
            platform={
                "min": binding.get("minimum_robogogogo", "0.22.0")
                if binding.get("adapter") in {"sb3-online", "tdmpc2-native"}
                else "0.21.0"
                if binding.get("adapter") == "lerobot-libero"
                else "0.20.0",
                "max_exclusive": "1.0.0",
            },
        )
        pending.rename(output)
    return manifest
