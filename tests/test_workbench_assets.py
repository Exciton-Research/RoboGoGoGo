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
