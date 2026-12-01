"""Immutable local package store. Inspection and installation execute no package code."""

import fcntl
import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from robogogogo_sdk.archives import export_package
from robogogogo_sdk.bundles import MAX_BUNDLE_FILES, export_bundle, verify_bundle
from robogogogo_sdk.packages import read_json, relative_file, sha256, verify_package
from robogogogo_sdk.references import PackageReference


class PackageStore:
    def __init__(self, workspace, *, include_bundled=False):
        self.root = Path(workspace).expanduser().resolve() / "packages"
        self.objects = self.root / "objects"
        self.objects.mkdir(parents=True, exist_ok=True)
        self.bundles = self.root / "bundles"
        self.bundles.mkdir(exist_ok=True)
        self._pending = {}
        self._pending_entries = {}
        if include_bundled:
            from .builtins import entries

            for folder, _ in entries():
                path = Path(str(folder))
                if not self.path(sha256(path / "package.json")).is_dir():
                    self.install(path)

    def path(self, identity):
        if identity in self._pending:
            return self._pending[identity]
        ordinary = self.objects / identity
        if ordinary.is_dir():
            return ordinary
        # A bundle's package directories become visible together in one rename.
        if len(identity) == 64 and all(c in "0123456789abcdef" for c in identity):
            for folder in sorted(self.bundles.iterdir()):
                candidate = folder / "packages" / identity
                if not folder.name.startswith(".") and candidate.is_dir():
                    return candidate
        return ordinary

    def verify(self, path, expected=None):
        return verify_package(path, expected=expected, platform_version=version("robogogogo"))

    def list(self):
        entries = {}
        folders = list(sorted(self.objects.iterdir()))
        for bundle in sorted(self.bundles.iterdir()):
            if bundle.name.startswith(".") or not bundle.is_dir():
                continue
            if sha256(bundle / "bundle.json") != bundle.name:
                raise ValueError("Installed bundle manifest changed")
            metadata = read_json(bundle / "bundle.json")
            folders.extend(bundle / "packages" / p["sha256"] for p in metadata["packages"])
        for folder in folders:
            if folder.name.startswith(".") or not folder.is_dir():
                continue
            manifest = read_json(folder / "package.json")
            if sha256(folder / "package.json") != folder.name:
                raise ValueError("Installed package manifest changed")
            entries.setdefault(folder.name, {**manifest, "sha256": folder.name})
        entries.update(self._pending_entries)
        return list(entries.values())

    def verify_source(self, path):
        if (Path(path) / "bundle.json").is_file():
            return verify_bundle(path, platform_version=version("robogogogo"))
        return self.verify(path)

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
                PackageReference(key, value[0], value[1]).to_dict()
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
            self.verify_source(path)
            if sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) > budget:
                raise ValueError("Package exceeds the size budget")
            yield path
            return
        with tempfile.TemporaryDirectory(prefix=".import-", dir=self.root) as folder:
            folder = Path(folder)
            try:
                archive = zipfile.ZipFile(path)
            except zipfile.BadZipFile as error:
                raise ValueError("Invalid package or bundle ZIP") from error
            with archive:
                names = set()
                total = 0
                file_limit = MAX_BUNDLE_FILES if "bundle.json" in archive.namelist() else 4097
                for item in archive.infolist():
                    if item.flag_bits & 1:
                        raise ValueError("Package and bundle ZIP files must not be encrypted")
                    if item.filename in names or item.external_attr >> 16 & 0o170000 == 0o120000:
                        raise ValueError("Package ZIP contains duplicate files or symlinks")
                    if item.is_dir():
                        relative_file(folder, item.filename.rstrip("/"))
                        continue
                    names.add(item.filename)
                    total += item.file_size
                    if total > budget or len(names) > file_limit:
                        raise ValueError("Package ZIP exceeds the size/file budget")
                    destination = relative_file(folder, item.filename)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        with archive.open(item) as source, destination.open("xb") as output:
                            shutil.copyfileobj(source, output)
                    except (zipfile.BadZipFile, NotImplementedError) as error:
                        raise ValueError("Invalid or unsupported package ZIP contents") from error
            self.verify_source(folder)
            yield folder

    def install(self, path, *, max_gb=2):
        with self.source(path, max_gb) as source, (self.root / ".install.lock").open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            if (source / "bundle.json").is_file():
                return self._install_bundle(source)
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

    def _install_bundle(self, source):
        """Validate a private snapshot, then publish the whole closure atomically."""
        from .compiler import validate_content

        bundle = self.verify_source(source)
        bundle_identity = sha256(source / "bundle.json")
        installed = {(p["id"], p["version"]): p for p in self.list()}
        for pin in bundle["packages"]:
            current = installed.get((pin["id"], pin["version"]))
            if current:
                if current["sha256"] != pin["sha256"]:
                    raise ValueError(
                        "Package versions are immutable; bundle conflicts with an installed package"
                    )
                self.lock(current)
        if all((p["id"], p["version"]) in installed for p in bundle["packages"]):
            return self.by_hash(bundle["root"]["sha256"])
        destination = self.bundles / bundle_identity
        if destination.is_dir():
            self.verify_source(destination)
            result = self.by_hash(bundle["root"]["sha256"])
            self.lock(result)
            return result
        with tempfile.TemporaryDirectory(prefix=".install-", dir=self.bundles) as temporary:
            temporary = Path(temporary)
            shutil.copy2(source / "bundle.json", temporary / "bundle.json")
            for pin in bundle["packages"]:
                prefix = Path("packages") / pin["sha256"]
                manifest = self.verify(source / prefix, pin["sha256"])
                for name in ("package.json", *manifest["files"]):
                    target = temporary / prefix / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(relative_file(source / prefix, name), target)
            self.verify_source(temporary)
            if sha256(temporary / "bundle.json") != bundle_identity:
                raise ValueError("Bundle manifest changed during installation")
            try:
                for pin in bundle["packages"]:
                    identity = pin["sha256"]
                    folder = temporary / "packages" / identity
                    self._pending[identity] = folder
                    self._pending_entries[identity] = {
                        **self.verify(folder, identity),
                        "sha256": identity,
                    }
                # All dependencies are staged, so graph validation cannot require
                # an install order or publish a partial dependency on failure.
                for selected in self._pending_entries.values():
                    self.lock(selected)
                    validate_content(self, selected)
            finally:
                self._pending.clear()
                self._pending_entries.clear()
            temporary.rename(destination)
        result = self.by_hash(bundle["root"]["sha256"])
        self.lock(result)
        return result

    def export(self, identity, output, *, include_dependencies=False):
        manifest = self.by_hash(identity)
        lock = self.lock(manifest)
        output = Path(output).expanduser().absolute()
        if output.exists() or output.is_symlink() or output.resolve().is_relative_to(self.root):
            raise ValueError("Choose a new export path outside the installed package store")
        if include_dependencies:
            return export_bundle(
                [self.path(p["sha256"]) for p in lock["packages"]], output, root=identity
            )
        return export_package(self.path(identity), output)
