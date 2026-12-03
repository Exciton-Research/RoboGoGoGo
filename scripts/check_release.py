"""Inspect built workbench wheels/sdists for legal files, assets, and private-file leaks.

Run after `npm run build --prefix studio` and `python -m build`.
No archive extraction, network access, or publication occurs here.
"""

import argparse
import hashlib
import io
import json
import re
import tarfile
import tomllib
import zipfile
from email import message_from_bytes
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
LEGAL = ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md")
FORBIDDEN = {
    ".git",
    ".aws",
    ".ssh",
    ".gnupg",
    ".venv",
    "node_modules",
    ".next",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    "runs",
    ".DS_Store",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_names(names, *, frontend=False):
    for name in names:
        path = PurePosixPath(name)
        require(not path.is_absolute() and ".." not in path.parts, f"Unsafe archive path: {name}")
        forbidden = set(path.parts) & FORBIDDEN
        # Runs is also a public page. Permit its exact generated/source files,
        # while keeping experiment folders excluded from every archive.
        run_files = {
            "index.html",
            "index.txt",
            "__next._tree.txt",
            "__next._full.txt",
            "__next.runs.__PAGE__.txt",
        }
        prefixes = ["robogogogo/web/runs/", "src/robogogogo/web/runs/"]
        if frontend:
            prefixes.append("runs/")
        asset_prefixes = [
            "robogogogo/web/_next/static/chunks/app/runs/",
            "src/robogogogo/web/_next/static/chunks/app/runs/",
        ]
        if frontend:
            asset_prefixes.append("_next/static/chunks/app/runs/")
        route_asset = (
            bool(re.fullmatch(r"page-[0-9a-f]+\.js", path.name))
            and str(path.parent) + "/" in asset_prefixes
        )
        if (
            route_asset
            or name == "studio/app/runs/page.tsx"
            or any(name == prefix + filename for prefix in prefixes for filename in run_files)
        ):
            forbidden.discard("runs")
        require(not forbidden, f"Local/private directory in release: {name}")
        require(
            not (path.name == ".env" or path.name.startswith(".env."))
            or path.name.endswith(".example"),
            f"Local environment file in release: {name}",
        )
        require(
            path.suffix
            not in (".pyc", ".p12", ".pfx", ".key", ".pem", ".node", ".so", ".dylib", ".dll"),
            f"Unexpected private, cache, or native binary file: {name}",
        )


def check_retired_implementation(names, *, source=False):
    retired = json.loads((ROOT / "tests/retired_tests.json").read_text())
    for path in retired["removed_implementation"]:
        name = path if source else path.removeprefix("src/")
        require(name not in names, f"Retired implementation in release: {name}")


def check_legal(names, read, prefix):
    for filename in LEGAL:
        name = prefix + filename
        require(name in names, f"Missing legal file: {name}")
        require(read(name) == (ROOT / filename).read_bytes(), f"Stale legal file: {name}")


def check_metadata(data):
    metadata = message_from_bytes(data)
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    require(metadata["Name"] == project["name"], "Unexpected distribution name")
    require(metadata["Version"] == project["version"], "Stale distribution version")
    require(metadata["License-Expression"] == "Apache-2.0", "Missing Apache-2.0 metadata")
    require(
        set(LEGAL).issubset(metadata.get_all("License-File", [])), "Missing license-file metadata"
    )


def check_web(names, read, prefix):
    for page in (
        "index.html",
        "workbench/index.html",
        "simulate/index.html",
        "train/index.html",
        "runs/index.html",
        "library/index.html",
        "simulators/index.html",
        "examples/index.html",
        "help/index.html",
        "models/index.html",
        "settings/index.html",
        "packages/index.html",
        "compare/index.html",
        "datasets/index.html",
    ):
        require(prefix + page in names, f"Missing workbench page: {prefix}{page}")
    for retired in (
        "examples/panda/index.html",
        "simulation/index.html",
        "workflow/index.html",
        "hardware/index.html",
        "execution/index.html",
    ):
        require(prefix + retired not in names, f"Retired standalone page in release: {retired}")
    check_legal(names, read, prefix)
    for thumbnail in ("openvla", "dual-arm", "xarm", "panda-push", "panda-pick-place"):
        name = prefix + f"examples/{thumbnail}.jpg"
        require(name in names, f"Missing example thumbnail: {name}")
        require(read(name).startswith(b"\xff\xd8"), f"Invalid example thumbnail: {name}")
    for family in ("dm-sans", "ibm-plex-mono"):
        require(
            any(
                n.startswith(prefix + "_next/static/media/")
                and family in n
                and n.endswith(".woff2")
                for n in names
            ),
            f"Missing bundled font: {family}",
        )


def check_workflows(names, read, prefix):
    source = ROOT / "src/robogogogo/workbench/workflows"
    for resource in (
        "ui.zip",
        "sample.zip",
        "openvla-sample.zip",
        "scene-assets.json",
        "ycb-objects.json",
    ):
        name = prefix + resource
        require(name in names, f"Missing workbench resource: {name}")
        require(read(name) == (source / resource).read_bytes(), f"Stale workbench resource: {name}")
    for preview in (source / "previews").glob("*.jpg"):
        name = prefix + "previews/" + preview.name
        require(name in names, f"Missing robot scene preview: {name}")
        require(read(name) == preview.read_bytes(), f"Stale robot scene preview: {name}")
    with zipfile.ZipFile(io.BytesIO(read(prefix + "ui.zip"))) as frontend:
        check_names(frontend.namelist(), frontend=True)
        check_web(set(frontend.namelist()), frontend.read, "")


def check_bundled_packages(names, read, prefix):
    root = prefix + "builtin_packages/"
    require(root + "index.json" in names, "Missing bundled package index")
    index = json.loads(read(root + "index.json"))
    require(len(index) >= 18, "Bundled package catalog is incomplete")
    for folder in index:
        base = root + folder + "/"
        require(base + "package.json" in names, "Missing bundled package manifest")
        manifest = json.loads(read(base + "package.json"))
        for name, identity in manifest["files"].items():
            require(base + name in names, "Missing bundled package file")
            data = read(base + name)
            require(
                len(data) == identity["bytes"]
                and hashlib.sha256(data).hexdigest() == identity["sha256"],
                "Bundled package checksum differs from its manifest",
            )


def check_wheel(path):
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        check_names(names)
        check_retired_implementation(names, source=path.suffix != ".whl")
        require(
            not any(
                n.startswith(("robogogogo/demo/", "robogogogo/studio/"))
                or n == "robogogogo/server.py"
                for n in names
            ),
            "Retired standalone backend in wheel",
        )
        metadata_files = [n for n in names if n.endswith(".dist-info/METADATA")]
        require(len(metadata_files) == 1, "Wheel requires exactly one METADATA file")
        metadata_name = metadata_files[0]
        check_metadata(archive.read(metadata_name))
        import configparser

        entries = configparser.ConfigParser()
        entries.read_string(
            archive.read(metadata_name.removesuffix("METADATA") + "entry_points.txt").decode()
        )
        commands = dict(entries["console_scripts"])
        require(
            commands
            == {
                "robogogogo": "robogogogo.__main__:main",
                "robogogogo-workbench": "robogogogo.workbench.__main__:main",
            },
            "Unexpected public launch commands",
        )
        check_legal(names, archive.read, metadata_name.removesuffix("METADATA") + "licenses/")
        if "robogogogo/web/index.html" in names:
            check_web(names, archive.read, "robogogogo/web/")
        check_workflows(names, archive.read, "robogogogo/workbench/workflows/")
        check_bundled_packages(names, archive.read, "robogogogo/")


def check_sdist(path):
    with tarfile.open(path, "r:gz") as archive:
        files = {}
        for member in archive.getmembers():
            require(
                not member.issym() and not member.islnk(), f"Link in source release: {member.name}"
            )
            require(
                ".." not in PurePosixPath(member.name).parts, f"Unsafe source path: {member.name}"
            )
            if member.isfile():
                _, separator, name = member.name.partition("/")
                require(bool(separator), "Source files require a top-level directory")
                files[name] = member
        names = set(files)
        check_names(names)
        check_retired_implementation(names, source=path.suffix != ".whl")

        def read(name):
            stream = archive.extractfile(files[name])
            require(stream is not None, f"Unreadable source file: {name}")
            return stream.read()

        check_legal(names, read, "")
        require("PKG-INFO" in names, "Source release is missing PKG-INFO")
        check_metadata(read("PKG-INFO"))
        if "src/robogogogo/web/index.html" in names:
            check_web(names, read, "src/robogogogo/web/")
        check_workflows(names, read, "src/robogogogo/workbench/workflows/")
        check_bundled_packages(names, read, "src/robogogogo/")
        require(
            not any(
                n.startswith(("src/robogogogo/demo/", "src/robogogogo/studio/"))
                or n in ("src/robogogogo/server.py", "robogo", "scripts/setup.sh")
                for n in names
            ),
            "Retired standalone code/launcher in source archive",
        )
        for name in (
            "README.md",
            "Makefile",
            "CONTRIBUTING.md",
            "SECURITY.md",
            "robogogogo",
            "scripts/launch-workbench.py",
            "scripts/setup-workbench.sh",
            "scripts/check_release.py",
            "studio/src/workbench/WorkflowEditor.tsx",
            "studio/package-lock.json",
            "studio/scripts/generate-notices.mjs",
            "tests/retired_tests.json",
            "docs/installation.md",
            "docs/visual-workflows.md",
            "studio/public/examples/openvla.jpg",
            "studio/public/examples/dual-arm.jpg",
            "studio/public/examples/xarm.jpg",
        ):
            require(name in names, f"Missing reproducible source/documentation: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    wheels, sdists = sorted(args.directory.glob("*.whl")), sorted(args.directory.glob("*.tar.gz"))
    try:
        require(
            bool(wheels) and bool(sdists),
            "Build a wheel and source archive before checking the release",
        )
        for path, check in [(p, check_wheel) for p in wheels] + [(p, check_sdist) for p in sdists]:
            check(path)
            print(
                f"Validated {path.name}: license metadata, legal notices, workbench assets, and file inventory"
            )
    except (ValueError, KeyError, OSError, zipfile.BadZipFile, tarfile.TarError) as error:
        parser.exit(1, f"Release check failed: {error}\n")


if __name__ == "__main__":
    main()
