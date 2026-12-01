"""Self-contained, exact dependency bundles. No application or runtime imports."""

import json
import tempfile
import zipfile
from importlib.resources import files
from pathlib import Path

from jsonschema import Draft202012Validator

from .packages import read_json, relative_file, sha256, verify_package
from .references import PackageReference

SCHEMA = "robogogogo-package-bundle-v1"
MAX_BUNDLE_FILES = 65_537


def bundle_schema():
    return json.loads(files("robogogogo_sdk").joinpath("schemas/bundle-v1.json").read_text())


def reference(manifest, identity):
    return PackageReference(manifest["id"], manifest["version"], identity).to_dict()


def validate_bundle(bundle, manifests):
    """Require exactly one complete, conflict-free transitive dependency closure."""
    errors = list(Draft202012Validator(bundle_schema()).iter_errors(bundle))
    if errors:
        raise ValueError(f"Invalid bundle manifest: {errors[0].message}")
    pins = bundle["packages"]
    if len({p["id"] for p in pins}) != len(pins) or len({p["sha256"] for p in pins}) != len(pins):
        raise ValueError("Bundle package identities must be distinct")
    if set(manifests) != {p["sha256"] for p in pins}:
        raise ValueError("Bundle package inventory differs from its manifest")
    for pin in pins:
        if reference(manifests[pin["sha256"]], pin["sha256"]) != pin:
            raise ValueError("Bundle package identity differs from its manifest pin")
    by_id = {pin["id"]: pin for pin in pins}
    if by_id.get(bundle["root"]["id"]) != bundle["root"]:
        raise ValueError("Bundle root must match an included package")
    visited, visiting = set(), set()

    def visit(pin):
        if pin["id"] in visiting:
            raise ValueError("Bundle dependency cycle")
        if pin["id"] in visited:
            return
        visiting.add(pin["id"])
        for dependency in manifests[pin["sha256"]]["dependencies"]:
            if by_id.get(dependency["id"]) != dependency:
                raise ValueError(
                    "Bundle is missing an exact dependency or contains conflicting pins"
                )
            visit(dependency)
        visiting.remove(pin["id"])
        visited.add(pin["id"])

    visit(bundle["root"])
    if visited != set(by_id):
        raise ValueError("Bundle contains packages outside the root dependency closure")
    if 1 + sum(1 + len(m["files"]) for m in manifests.values()) > MAX_BUNDLE_FILES:
        raise ValueError("Bundle exceeds the file budget")
    return bundle


def verify_bundle(root, *, platform_version=None):
    root = Path(root).expanduser().resolve()
    bundle = read_json(relative_file(root, "bundle.json"))
    errors = list(Draft202012Validator(bundle_schema()).iter_errors(bundle))
    if errors:
        raise ValueError(f"Invalid bundle manifest: {errors[0].message}")
    manifests, expected = {}, {"bundle.json"}
    for pin in bundle["packages"]:
        prefix = f"packages/{pin['sha256']}"
        folder = relative_file(root, prefix)
        manifest = verify_package(folder, expected=pin["sha256"], platform_version=platform_version)
        manifests[pin["sha256"]] = manifest
        expected.update(f"{prefix}/{name}" for name in ("package.json", *manifest["files"]))
    validate_bundle(bundle, manifests)
    actual = {
        p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() or p.is_symlink()
    }
    if actual != expected:
        raise ValueError("Bundle contains unlisted files")
    return bundle


def export_bundle(packages, output, *, root):
    """Export only explicit verified packages; root is its manifest SHA256."""
    sources, manifests = {}, {}
    for path in packages:
        path = Path(path).expanduser().resolve()
        identity = sha256(path / "package.json")
        if identity in sources:
            raise ValueError("Bundle sources must be distinct")
        manifests[identity] = verify_package(path, expected=identity)
        sources[identity] = path
    if root not in manifests:
        raise ValueError("Select an included root package")
    bundle = {
        "schema": SCHEMA,
        "root": reference(manifests[root], root),
        "packages": sorted((reference(m, h) for h, m in manifests.items()), key=lambda p: p["id"]),
    }
    validate_bundle(bundle, manifests)
    output = Path(output).expanduser().absolute()
    if (
        output.exists()
        or output.is_symlink()
        or any(output.resolve().is_relative_to(p) for p in sources.values())
    ):
        raise ValueError("Choose a new bundle export path outside its packages")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".zip", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("bundle.json", json.dumps(bundle, indent=2) + "\n")
            for pin in bundle["packages"]:
                identity = pin["sha256"]
                for name in ("package.json", *manifests[identity]["files"]):
                    archive.write(sources[identity] / name, f"packages/{identity}/{name}")
        for identity, source in sources.items():
            verify_package(source, expected=identity)
        temporary.rename(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output
