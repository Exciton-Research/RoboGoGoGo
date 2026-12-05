"""Workspace-owned copies of verified portable generated datasets."""

import json
import os
import re
import shlex
import shutil
import tempfile
import time
import uuid
from pathlib import Path

from robogogogo_sdk.datasets import read_dataset_manifest, relative_dataset_file

from ..datasets import file_hash, import_dataset_bundle, inspect_dataset
from ..report import create_report


class Datasets:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def directory(self, identity):
        if not re.fullmatch(r"[a-f0-9]{32}", identity):
            raise KeyError("Dataset not found")
        path = self.root / identity
        if not (path / "receipt.json").is_file():
            raise KeyError("Dataset not found")
        return path

    def get(self, identity):
        root = self.directory(identity)
        return json.loads((root / "receipt.json").read_text())

    def list(self):
        return sorted(
            (self.get(path.parent.name) for path in self.root.glob("*/receipt.json")),
            key=lambda row: row["created_at"],
            reverse=True,
        )

    def import_bundle(self, archive):
        identity = uuid.uuid4().hex
        folder = self.root / identity
        inspection = import_dataset_bundle(archive, folder)
        try:
            manifest = read_dataset_manifest(folder)
            value = dict(
                id=identity,
                name=str(
                    manifest.get("name") or manifest.get("benchmark", "Imported robot experience")
                )[:120],
                created_at=time.time(),
                origin="user-import",
                inspection=inspection,
                bundle_sha256=file_hash(archive),
                dataset_directory=str(folder),
                training_command=shlex.join(
                    [
                        "python",
                        "-m",
                        "robopolicy",
                        "train",
                        "--recipe",
                        "goalbc-native",
                        "--dataset",
                        str(folder),
                        "--output",
                        str(self.root.parent / "training" / identity),
                    ]
                ),
            )
            (folder / "receipt.json").write_text(json.dumps(value, indent=2, allow_nan=False))
            return value
        except BaseException:
            shutil.rmtree(folder)
            raise

    def report(self, identity):
        folder = self.directory(identity)
        inspect_dataset(folder)
        output = folder / "inspection.html"
        if output.exists():
            return output
        manifest = read_dataset_manifest(folder)
        # The established offline inspector takes flat episode names. Hard-link
        # owned recordings into a temporary view; never rewrite source archives.
        with tempfile.TemporaryDirectory(prefix=".report-", dir=folder) as temporary:
            temporary = Path(temporary)
            rows = []
            for index, row in enumerate(manifest["episodes"]):
                source = relative_dataset_file(folder, row["path"])
                name = f"episode-{index:06d}.zip"
                try:
                    os.link(source, temporary / name)
                except OSError:
                    shutil.copyfile(source, temporary / name)
                rows.append(
                    dict(
                        episode=name,
                        seed=row["layout_seed"],
                        split=row["split"],
                        success=row["success"],
                        steps=row["steps"],
                        status="imported",
                        error=None,
                    )
                )
            (temporary / "summary.json").write_text(
                json.dumps(
                    dict(
                        schema="robogogogo-workbench-run-v1",
                        origin="simulation",
                        policy="Imported recorded teacher",
                        complete=True,
                        episodes=rows,
                        scope="Recorded teacher outcomes; no learned-policy score.",
                    )
                )
            )
            create_report(temporary, temporary / "inspection.html", camera_samples=16)
            # Concurrent report requests can produce the same immutable evidence.
            os.replace(temporary / "inspection.html", output)
        return output
