"""Locate the shared frontend without requiring Node.js in Python installations."""

import hashlib
import io
import zipfile
from importlib.resources import files
from pathlib import Path

REQUIRED_PAGES = (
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
    "compare/index.html",
    "datasets/index.html",
)


def _complete(directory):
    return all((directory / page).is_file() for page in REQUIRED_PAGES)


def static_directory(workspace):
    """Extract the versioned, tracked UI bundle into a local workspace cache."""
    resource = files("robogogogo.workbench.workflows").joinpath("ui.zip")
    if not resource.is_file():
        raise OSError(
            "This package has no bundled UI. Build it with npm run build --prefix studio, "
            "or install a complete release wheel."
        )
    content = resource.read_bytes()
    digest = hashlib.sha256(content).hexdigest()[:16]
    target = Path(workspace) / "frontend" / digest
    if not _complete(target):
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            base = target.resolve()
            for item in archive.infolist():
                if not (base / item.filename).resolve().is_relative_to(base):
                    raise ValueError("Invalid bundled UI member")
            archive.extractall(target)
        if not _complete(target):
            raise OSError("The bundled UI is incomplete; reinstall a complete release.")
    return target
