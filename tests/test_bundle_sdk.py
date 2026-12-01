import json
import subprocess
import sys
import zipfile

import pytest
from robogogogo_sdk.builders import seal
from robogogogo_sdk.bundles import export_bundle, validate_bundle, verify_bundle
from robogogogo_sdk.packages import sha256


def content(root, identity, dependencies=None):
    root.mkdir()
    (root / "entry.json").write_text('{"steps":400}')
    manifest = seal(
        root,
        identity=identity,
        package_version="0.1.0",
        kind="settings",
        name="Bundle fixture",
        description="Synthetic public data",
        dependencies=dependencies,
    )
    return {
        "id": manifest["id"],
        "version": manifest["version"],
        "sha256": sha256(root / "package.json"),
    }


@pytest.fixture
def bundle(tmp_path):
    leaf, root = tmp_path / "leaf", tmp_path / "root"
    pin = content(leaf, "example/leaf")
    selected = content(root, "example/root", [pin])
    archive = export_bundle([root, leaf], tmp_path / "shared.zip", root=selected["sha256"])
    folder = tmp_path / "extracted"
    with zipfile.ZipFile(archive) as stream:
        stream.extractall(folder)  # Only this test's SDK-generated archive.
    return folder, selected, pin


def test_bundle_roundtrip_verifies_without_application_imports(bundle):
    folder, selected, leaf = bundle
    result = verify_bundle(folder, platform_version="0.20.0")
    assert result["root"] == selected
    assert result["packages"] == [leaf, selected]
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from robogogogo_sdk import verify_bundle; "
            "verify_bundle(sys.argv[1]); "
            "assert not {'robogogogo','torch','numpy','jax','fastapi','gymnasium'} & sys.modules.keys()",
            str(folder),
        ],
        check=True,
    )


def test_bundle_rejects_tampered_files_extra_files_and_wrong_root(bundle):
    folder, selected, leaf = bundle
    extra = folder / "extra.txt"
    extra.write_text("Unlisted fixture")
    with pytest.raises(ValueError, match="unlisted"):
        verify_bundle(folder)
    extra.unlink()
    (folder / "packages" / leaf["sha256"] / "entry.json").write_text('{"steps":1}')
    with pytest.raises(ValueError, match="checksum"):
        verify_bundle(folder)


def test_export_requires_complete_closure_and_never_overwrites(tmp_path):
    leaf, root, unused = [tmp_path / name for name in ("leaf", "root", "unused")]
    dependency = content(leaf, "example/leaf")
    selected = content(root, "example/root", [dependency])
    content(unused, "example/unrelated")
    output = tmp_path / "export.zip"
    with pytest.raises(ValueError, match="missing an exact dependency"):
        export_bundle([root], output, root=selected["sha256"])
    assert not output.exists()
    with pytest.raises(ValueError, match="outside the root"):
        export_bundle([root, leaf, unused], output, root=selected["sha256"])
    assert not output.exists()
    export_bundle([root, leaf], output, root=selected["sha256"])
    expected = output.read_bytes()
    with pytest.raises(ValueError, match="new bundle export path"):
        export_bundle([root, leaf], output, root=selected["sha256"])
    assert output.read_bytes() == expected


def test_bundle_manifest_cannot_reassign_a_package_identity(bundle):
    folder, selected, leaf = bundle
    file = folder / "bundle.json"
    data = json.loads(file.read_text())
    data["root"] = {**selected, "version": "0.2.0"}
    file.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="root must match"):
        verify_bundle(folder)
    data["root"] = selected
    data["packages"][0] = {**leaf, "id": "example/wrong"}
    file.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="identity differs"):
        verify_bundle(folder)


def test_dependency_cycles_and_conflicting_version_pins_are_rejected():
    a = {"id": "example/root", "version": "0.1.0", "sha256": "a" * 64}
    b = {"id": "example/leaf", "version": "0.1.0", "sha256": "b" * 64}
    bundle = {"schema": "robogogogo-package-bundle-v1", "root": a, "packages": [a, b]}
    manifests = {a["sha256"]: {**a, "dependencies": [b]}, b["sha256"]: {**b, "dependencies": [a]}}
    with pytest.raises(ValueError, match="cycle"):
        validate_bundle(bundle, manifests)
    manifests[b["sha256"]]["dependencies"] = []
    manifests[a["sha256"]]["dependencies"] = [{**b, "version": "0.2.0"}]
    with pytest.raises(ValueError, match="conflicting pins"):
        validate_bundle(bundle, manifests)
