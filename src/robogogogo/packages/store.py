"""Immutable local package store. Inspection and installation execute no package code."""

import fcntl
import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from robogogogo_sdk.packages import read_json, relative_file, sha256, verify_package


class PackageStore:
    def __init__(self, workspace, *, include_bundled=False):
        self.root = Path(workspace).expanduser().resolve() / "packages"
        self.objects = self.root / "objects"
        self.objects.mkdir(parents=True, exist_ok=True)
        self._pending = {}
        if include_bundled:
            from .builtins import entries

            for folder, _ in entries():
                path = Path(str(folder))
                if not (self.objects / sha256(path / "package.json")).is_dir():
                    self.install(path)

    def path(self, identity):
        return self._pending.get(identity, self.objects / identity)

    def verify(self, path, expected=None):
        return verify_package(path, expected=expected, platform_version=version("robogogogo"))

    def list(self):
        entries = []
        for folder in sorted(self.objects.iterdir()):
            if folder.name.startswith(".") or not folder.is_dir():
                continue
            manifest = read_json(folder / "package.json")
            if sha256(folder / "package.json") != folder.name:
                raise ValueError("Installed package manifest changed")
            entries.append({**manifest, "sha256": folder.name})
        return entries

    def get(self, identity, package_version=None):
        choices = [
            p
            for p in self.list()
            if p["id"] == identity and (package_version is None or p["version"] == package_version)
        ]
        if len(choices) != 1:
            raise ValueError("Select one installed package ID and exact version")
        return choices[0]

    def by_hash(self, identity):
        choices = [p for p in self.list() if p["sha256"] == identity]
        if len(choices) != 1:
            raise ValueError("Package is not installed")
        return choices[0]

    def lock(self, manifest, *, source=None):
        resolved, visiting = {}, set()

        def visit(item):
            if item["id"] in visiting:
                raise ValueError("Package dependency cycle")
            if item["id"] in resolved:
                if resolved[item["id"]] != (item["version"], item["sha256"]):
                    raise ValueError("Conflicting package dependencies")
                return
            self.verify(
                source
                if source is not None and item["id"] == manifest["id"]
                else self.path(item["sha256"]),
                item["sha256"],
            )
            visiting.add(item["id"])
            for dependency in item["dependencies"]:
                installed = self.get(dependency["id"], dependency["version"])
                if installed["sha256"] != dependency["sha256"]:
                    raise ValueError("Dependency manifest checksum differs from its pin")
                visit(installed)
            visiting.remove(item["id"])
            resolved[item["id"]] = (item["version"], item["sha256"])

        visit(manifest)
        return {
            "schema": "robogogogo-package-lock-v1",
            "packages": [
                {"id": key, "version": value[0], "sha256": value[1]}
                for key, value in sorted(resolved.items())
            ],
        }

    def verify_lock(self, lock):
        if (
            not isinstance(lock, dict)
            or lock.get("schema") != "robogogogo-package-lock-v1"
            or not isinstance(lock.get("packages"), list)
        ):
            raise ValueError("Invalid package dependency lock")
        declared = {p["id"]: (p["version"], p["sha256"]) for p in lock["packages"]}
        if not declared or len(declared) != len(lock["packages"]) or len(declared) > 256:
            raise ValueError("Package lock must contain distinct bounded identities")
        for reference in lock["packages"]:
            item = self.get(reference["id"], reference["version"])
            if item["sha256"] != reference["sha256"]:
                raise ValueError("Package lock differs from the installed version")
            for dependency in self.lock(item)["packages"]:
                if declared.get(dependency["id"]) != (dependency["version"], dependency["sha256"]):
                    raise ValueError("Package lock omitted or changed a dependency")
        return lock

    @contextmanager
    def source(self, path, max_gb=2):
        path = Path(path).expanduser().resolve()
        if type(max_gb) not in (int, float) or not 0 < max_gb <= 100:
            raise ValueError("Choose a package budget between 0 and 100 GB")
        budget = int(max_gb * 1_000_000_000)
        if path.is_dir():
            manifest = self.verify(path)
            if sum(p["bytes"] for p in manifest["files"].values()) > budget:
                raise ValueError("Package exceeds the size budget")
            yield path
            return
        with tempfile.TemporaryDirectory(prefix=".import-", dir=self.root) as folder:
            folder = Path(folder)
            with zipfile.ZipFile(path) as archive:
                names = set()
                total = 0
                for item in archive.infolist():
                    if item.is_dir():
                        continue
                    if item.filename in names or item.external_attr >> 16 & 0o170000 == 0o120000:
                        raise ValueError("Package ZIP contains duplicate files or symlinks")
                    names.add(item.filename)
                    total += item.file_size
                    if total > budget or len(names) > 4097:
                        raise ValueError("Package ZIP exceeds the size/file budget")
                    destination = relative_file(folder, item.filename)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(item) as source, destination.open("xb") as output:
                        shutil.copyfileobj(source, output)
            self.verify(folder)
            yield folder

    def install(self, path, *, max_gb=2):
        with self.source(path, max_gb) as source, (self.root / ".install.lock").open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            manifest = self.verify(source)
            identity = sha256(source / "package.json")
            current = [
                p
                for p in self.list()
                if (p["id"], p["version"]) == (manifest["id"], manifest["version"])
            ]
            if current:
                if current[0]["sha256"] != identity:
                    raise ValueError("Package versions are immutable; choose a new version")
                self.lock(current[0])
                return current[0]
            # Require dependencies before changing the installed inventory.
            for dependency in manifest["dependencies"]:
                installed = self.get(dependency["id"], dependency["version"])
                if installed["sha256"] != dependency["sha256"]:
                    raise ValueError("Installed dependency does not match its manifest pin")
                self.lock(installed)
            result = {**manifest, "sha256": identity}
            self.lock(result, source=source)
            self._pending[identity] = source
            try:
                from .compiler import validate_content

                validate_content(self, result)
            finally:
                self._pending.pop(identity, None)
            with tempfile.TemporaryDirectory(prefix=".install-", dir=self.objects) as temporary:
                temporary = Path(temporary)
                for name in ("package.json", *manifest["files"]):
                    target = relative_file(temporary, name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(relative_file(source, name), target)
                self.verify(temporary, identity)
                temporary.rename(self.objects / identity)
            self.lock(result)
            return result

    def export(self, identity, output):
        manifest = self.by_hash(identity)
        self.lock(manifest)
        output = Path(output).expanduser().absolute()
        if output.exists() or output.is_symlink() or output.resolve().is_relative_to(self.root):
            raise ValueError("Choose a new export path outside the installed package store")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=output.parent, suffix=".zip", delete=False
        ) as temporary:
            temporary = Path(temporary.name)
        try:
            with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for name in ("package.json", *manifest["files"]):
                    archive.write(self.objects / identity / name, name)
            temporary.rename(output)
        finally:
            temporary.unlink(missing_ok=True)
        return output
