"""Export an explicitly inventoried package for transfer to another workspace."""

import tempfile
import zipfile
from pathlib import Path

from .packages import sha256, verify_package
from .references import PackageReference


def export_package(source, output):
    source, output = Path(source).resolve(), Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(source):
        raise ValueError("Choose a new export path outside the package directory")
    expected = sha256(source / "package.json")
    manifest = verify_package(source, expected=expected)
    reference = PackageReference(manifest["id"], manifest["version"], expected)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".zip", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in ("package.json", *manifest["files"]):
                archive.write(source / name, name)
        verify_package(source, expected=reference.sha256)
        temporary.rename(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output
