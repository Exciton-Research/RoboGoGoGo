"""Downloaded LIBERO assets and runtime configuration must resolve together."""

import json
import sys
import types
from types import SimpleNamespace

import pytest

from robogogogo.workbench import libero_backend
from robogogogo.workbench.assets import download_assets
from robogogogo.workbench.workflows import prepare
from robogogogo.workbench.workflows.jobs import JobManager

yaml = pytest.importorskip("yaml")


def assets_at(path):
    for name in libero_backend.LIBERO_ASSET_GROUPS:
        (path / name).mkdir(parents=True)
        (path / name / "object.xml").write_text("<mujoco/>")
    return path


@pytest.fixture
def native(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in (
        "LIBERO_CONFIG_PATH",
        "ROBOGOGOGO_LIBERO_ASSETS",
        "ROBOGOGOGO_MANAGED_LIBERO_CONFIG",
    ):
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "runtime/libero/libero"
    for name in ("bddl_files", "init_files"):
        (root / name).mkdir(parents=True)
    config = tmp_path / "runs/workbench/libero-config/config.yaml"
    package = types.ModuleType("libero")
    upstream = types.ModuleType("libero.libero")
    upstream.config_file = str(config)
    upstream._assets_path_cache = None
    package.libero = upstream
    monkeypatch.setitem(sys.modules, "libero", package)
    monkeypatch.setitem(sys.modules, "libero.libero", upstream)
    monkeypatch.setattr(
        libero_backend.util,
        "find_spec",
        lambda _: SimpleNamespace(submodule_search_locations=[str(root.parent)]),
    )
    return root, config, upstream


def test_relocated_default_config_uses_current_cached_assets_without_data_moves(native):
    root, config, upstream = native
    cached = assets_at(config.parent.parent / "libero-assets")
    config.parent.mkdir(parents=True)
    original = yaml.safe_dump(
        {
            name: f"/retired/checkout/{name}"
            for name in ("assets", "benchmark_root", "bddl_files", "init_states", "datasets")
        }
    )
    config.write_text(original)
    libero_backend.prepare_libero()
    values = yaml.safe_load(config.read_text())
    assert values["assets"] == str(cached)
    assert values["bddl_files"] == str(root / "bddl_files")
    assert values["init_states"] == str(root / "init_files")
    assert upstream._assets_path_cache == str(cached)
    backups = list(config.parent.glob("config.yaml.before-relocation-*"))
    assert len(backups) == 1 and backups[0].read_text() == original
    before = config.stat().st_mtime_ns
    libero_backend.prepare_libero()
    assert config.stat().st_mtime_ns == before


def test_explicit_custom_configuration_is_preserved(native, tmp_path, monkeypatch):
    root, _, upstream = native
    config = tmp_path / "custom/config.yaml"
    custom_assets = assets_at(tmp_path / "custom-assets")
    config.parent.mkdir()
    original = yaml.safe_dump(
        {"assets": str(custom_assets), "bddl_files": str(root / "bddl_files")}
    )
    config.write_text(original)
    upstream.config_file = str(config)
    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(config.parent))
    libero_backend.prepare_libero()
    assert config.read_text() == original
    assert upstream._assets_path_cache == str(custom_assets)


def test_downloader_uses_the_resolved_configuration_directory(native, tmp_path, monkeypatch):
    _, config, _ = native
    configured = assets_at(tmp_path / "configured-assets")
    config.parent.mkdir(parents=True)
    config.write_text(yaml.safe_dump({"assets": str(configured)}))
    requested = []
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(
            HfApi=lambda: SimpleNamespace(repo_info=lambda *a, **k: SimpleNamespace(sha="a" * 40)),
            snapshot_download=lambda *a, **k: requested.append(k["local_dir"]),
        ),
    )
    result = download_assets("libero", [])
    assert requested == [configured]
    assert result["directory"] == str(configured)


def test_preparation_reuses_resolved_cache_instead_of_stale_yaml_path(
    native, tmp_path, monkeypatch
):
    _, _, upstream = native
    cached = assets_at(tmp_path / "cached")
    monkeypatch.setenv("ROBOGOGOGO_LIBERO_ASSETS", str(cached))
    upstream.get_libero_path = lambda _: "/missing/old-checkout/assets"
    monkeypatch.setattr(libero_backend, "prepare_libero", lambda: upstream)
    monkeypatch.setattr(
        prepare, "download_assets", lambda *a: pytest.fail("Cache is already complete")
    )
    monkeypatch.setattr(sys, "argv", ["prepare", "libero"])
    prepare.main()
    assert upstream._assets_path_cache == str(cached)


def test_preparation_cannot_report_success_for_download_to_another_directory(
    native, tmp_path, monkeypatch
):
    _, _, upstream = native
    missing = tmp_path / "missing"
    monkeypatch.setenv("ROBOGOGOGO_LIBERO_ASSETS", str(missing))
    monkeypatch.setattr(libero_backend, "prepare_libero", lambda: upstream)
    monkeypatch.setattr(
        prepare, "download_assets", lambda *a: {"directory": str(tmp_path / "wrong")}
    )
    monkeypatch.setattr(sys, "argv", ["prepare", "libero"])
    with pytest.raises(FileNotFoundError, match="preparation is incomplete"):
        prepare.main()


@pytest.mark.parametrize("mode", ["checkout-cache", "checkout", "installed"])
def test_prepare_and_scene_children_share_asset_and_config_roots(tmp_path, monkeypatch, mode):
    for name in (
        "LIBERO_CONFIG_PATH",
        "ROBOGOGOGO_LIBERO_ASSETS",
        "ROBOGOGOGO_MANAGED_LIBERO_CONFIG",
    ):
        monkeypatch.delenv(name, raising=False)
    checkout = None if mode == "installed" else tmp_path / "checkout"
    if checkout:
        checkout.mkdir()
    cached = checkout / "runs/workbench/libero-assets" if mode == "checkout-cache" else None
    if cached:
        cached.mkdir(parents=True)
    workspace = tmp_path / "workspace"
    manager = JobManager(workspace / "jobs", checkout=checkout)
    identity = "a" * 32
    manager.jobs[identity] = {
        "id": identity,
        "status": "succeeded",
        "graph": {"nodes": [{"id": "task", "type": "task"}]},
        "nodes": {"task": {"status": "running"}},
    }
    manager._save(manager.jobs[identity])
    output = manager.root / identity / "environment.json"
    script = "import os,json,sys; from pathlib import Path; Path(sys.argv[1]).write_text(json.dumps({k:os.environ[k] for k in ['LIBERO_CONFIG_PATH','ROBOGOGOGO_LIBERO_ASSETS']}))"
    try:
        manager._command(
            identity,
            "task",
            [sys.executable, "-c", script, str(output)],
            "Read child configuration",
        )
        result = json.loads(output.read_text())
        assert result == {
            "LIBERO_CONFIG_PATH": str(workspace / "assets/libero-config"),
            "ROBOGOGOGO_LIBERO_ASSETS": str(cached or workspace / "assets/libero"),
        }
    finally:
        manager.close()
