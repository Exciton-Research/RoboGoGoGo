"""Placeholder SDK directories must not skip actual simulator asset packs."""

import io
import sys
import zipfile
from types import SimpleNamespace

from robogogogo.workbench.assets import download_assets
from robogogogo.workbench.workflows import prepare


def test_robocasa_preparation_checks_completed_downloads_not_bundled_directories(monkeypatch):
    requested = []
    monkeypatch.setattr(sys, "argv", ["prepare", "robocasa"])
    monkeypatch.setattr(
        prepare, "download_assets", lambda backend, names: requested.append((backend, names))
    )
    prepare.main()
    assert requested == [
        ("robocasa", ["tex", "fixtures_lw", "objs_lw", "objs_objaverse", "objs_aigen"])
    ]


def test_robocasa_adds_missing_pack_to_stub_directory_and_reuses_completed_download(
    tmp_path, monkeypatch
):
    folder = tmp_path / "fixtures"
    folder.mkdir()
    (folder / "bundled-registry.yaml").write_text("A bundled registry is not the mesh pack.")
    registry = {
        "fixtures_lw": {"folder": str(folder), "url": "https://assets.example/fixtures.zip"}
    }
    monkeypatch.setitem(
        sys.modules,
        "robocasa.scripts.download_kitchen_assets",
        SimpleNamespace(DOWNLOAD_ASSET_REGISTRY=registry),
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("fixtures/sinks/Sink025/model.xml", "<mujoco/>")
    downloads = []

    def open_url(url, *, timeout):
        downloads.append(url)
        return io.BytesIO(buffer.getvalue())

    monkeypatch.setattr("urllib.request.urlopen", open_url)
    download_assets("robocasa", ["fixtures_lw"])
    assert (folder / "sinks/Sink025/model.xml").read_text() == "<mujoco/>"
    assert (folder / "bundled-registry.yaml").is_file()
    download_assets("robocasa", ["fixtures_lw"])
    assert len(downloads) == 1


def test_completed_native_asset_check_skips_reimports_but_detects_removed_assets(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("ROBOGOGOGO_ASSET_DIR", str(tmp_path / "workspace-assets"))
    monkeypatch.setattr(prepare.metadata, "version", lambda name: "1.0")
    monkeypatch.setattr(sys, "argv", ["prepare", "robocasa"])
    folder = tmp_path / "meshes"
    folder.mkdir()
    mesh = folder / "mesh.xml"
    mesh.write_text("<mujoco/>")
    marker = tmp_path / "completed"
    marker.write_text("native extraction completed")
    calls = []

    def native_check(backend, names):
        calls.append(backend)
        mesh.write_text("<mujoco/>")
        marker.write_text("native extraction completed")
        return {"paths": [str(folder)], "receipts": [str(marker)]}

    monkeypatch.setattr(prepare, "download_assets", native_check)
    prepare.main()
    prepare.main()
    assert calls == ["robocasa"]
    marker.unlink()
    prepare.main()
    assert calls == ["robocasa", "robocasa"]
    mesh.unlink()
    prepare.main()
    assert calls == ["robocasa", "robocasa", "robocasa"]


def test_preparation_cache_changes_with_runtime_version_and_maniskill_asset_root(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("ROBOGOGOGO_ASSET_DIR", str(tmp_path))
    monkeypatch.setattr(prepare.metadata, "version", lambda name: "1.0")
    first = prepare.preparation_cache("maniskill", ["panda"], "PickCube-v1")
    assert first != prepare.preparation_cache("maniskill", ["fetch"], "PickCube-v1")
    assert first != prepare.preparation_cache("maniskill", ["panda"], "PickSingleYCB-v1")
    monkeypatch.setenv("MS_ASSET_DIR", str(tmp_path / "other-assets"))
    assert first != prepare.preparation_cache("maniskill", ["panda"], "PickCube-v1")
    second = prepare.preparation_cache("maniskill", ["panda"], "PickCube-v1")
    monkeypatch.setattr(prepare.metadata, "version", lambda name: "2.0")
    assert second != prepare.preparation_cache("maniskill", ["panda"], "PickCube-v1")


def test_failed_native_preparation_never_creates_a_fast_path(tmp_path, monkeypatch):
    import pytest

    monkeypatch.setenv("ROBOGOGOGO_ASSET_DIR", str(tmp_path))
    monkeypatch.setattr(prepare.metadata, "version", lambda name: "1.0")
    monkeypatch.setattr(sys, "argv", ["prepare", "robocasa"])

    def fail(*args):
        raise OSError("Interrupted extraction")

    monkeypatch.setattr(prepare, "download_assets", fail)
    with pytest.raises(OSError, match="Interrupted extraction"):
        prepare.main()
    assert not list(tmp_path.rglob("*.json"))
