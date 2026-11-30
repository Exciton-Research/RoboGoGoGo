"""Build explicitly selected public content; never crawl a user workspace."""

import json
import shutil
from pathlib import Path

from robogogogo_sdk.packages import sha256, verify_package


def seal(root, *, identity, package_version, kind, name, description, dependencies=None):
    root = Path(root)
    manifest = {
        "schema": "robogogogo-package-v1",
        "id": identity,
        "version": package_version,
        "kind": kind,
        "name": name,
        "description": description,
        "license": "Apache-2.0",
        "platform": {"min": "0.19.0", "max_exclusive": "1.0.0"},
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


def from_release(release, output, *, identity, package_version="0.1.0", kind="workflow"):
    from ..workbench.workflows.model_releases import build_import, verify

    if kind not in {"workflow", "environment", "policy"}:
        raise ValueError("Release conversion supports workflow, environment or policy packages")
    release, output = Path(release).expanduser().resolve(), Path(output).expanduser().absolute()
    native = verify(release)
    result = build_import(output, {"source": "local", "checkpoint": str(release)})
    if result["graph"] is None:
        raise ValueError("This model release has no supported native simulation binding")
    graph = result["graph"]
    for node in graph["nodes"]:
        params = node["parameters"]
        if node["type"] == "task":
            params["config"]["kwargs"]["definition"] = "package://self/release/environment.json"
            params["model_release"]["checkpoint"] = "package://self/release"
        if node["type"] == "policy":
            params["checkpoint"] = "package://self/release"
    if kind == "environment":
        entry = {
            "presets": [
                {
                    "name": native["model_id"],
                    "description": "Native environment from a verified model release",
                    "config": graph["nodes"][0]["parameters"]["config"],
                    "model_release": graph["nodes"][0]["parameters"]["model_release"],
                }
            ]
        }
    elif kind == "policy":
        entry = {
            "policy": graph["nodes"][2]["parameters"],
            "language_conditioned": result["release"]["provenance"].get("language_conditioned"),
            "binding": result["release"]["binding"],
        }
    else:
        entry = graph
    # The source is an explicit verified inference release, not its training directory.
    output.mkdir(parents=True, exist_ok=False)
    (output / "release").mkdir()
    for name in ("release.json", *native["files"]):
        destination = output / "release" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(release / name, destination)
    shutil.copy2(release / "LICENSE", output / "LICENSE")
    (output / "entry.json").write_text(json.dumps(entry, indent=2) + "\n")
    return seal(
        output,
        identity=identity,
        package_version=package_version,
        kind=kind,
        name=native["model_id"],
        description="Verified native model/environment integration; see bundled model card for its evidence and scope",
    )
