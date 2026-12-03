"""Catalog upgrades preserve historical packages and keep job control responsive."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from robogogogo_sdk.builders import seal

from robogogogo.packages.store import PackageStore
from robogogogo.workbench.backends import BUILTINS
from robogogogo.workbench.workflows.api import create_app


@pytest.mark.parametrize(
    "identity",
    ["robogogogo/native-simulator-environments", "robogogogo/maze-navigation-environments"],
)
def test_old_bundled_package_stays_inspectable_without_restoring_removed_scenes(
    tmp_path, monkeypatch, identity
):
    retained = tmp_path / "retained"
    retained.mkdir()
    (retained / "entry.json").write_text(
        json.dumps(
            {
                "presets": [
                    {
                        "id": "retired-drone",
                        "name": "Retained old drone configuration",
                        "description": "Preserved immutable historical configuration",
                        "config": {
                            "backend": "retired-adapter",
                            "task": "CtrlAviary",
                            "instruction": "Old configuration",
                            "robots": ["CF2X"],
                        },
                    }
                ]
            }
        )
    )
    (retained / "LICENSE").write_text("Apache-2.0 fixture")
    seal(
        retained,
        identity=identity,
        package_version="0.1.0",
        kind="environment",
        name="Old bundled robot environments",
        description="Retained immutable fixture",
    )
    workspace = tmp_path / "workspace"
    store = PackageStore(workspace)
    with monkeypatch.context() as previous_version:
        previous_version.setitem(
            BUILTINS,
            "retired-adapter",
            ("gym_pybullet_drones", "removed.drone", "RemovedEnvironment"),
        )
        installed = store.install(retained)
    before = (store.path(installed["sha256"]) / "entry.json").read_bytes()
    with TestClient(create_app(workspace=workspace / "jobs")) as client:
        response = client.get("/api/workbench/catalog")
        assert response.status_code == 200
        assert not any(
            p["id"].startswith("package-" + installed["sha256"]) for p in response.json()["presets"]
        )
        assert client.get("/api/workbench/packages").status_code == 200
    assert (store.path(installed["sha256"]) / "entry.json").read_bytes() == before
    assert store.by_hash(installed["sha256"]) == installed


def test_catalog_file_reads_do_not_block_health_checks(tmp_path, monkeypatch):
    from robogogogo.packages import compiler

    started, release = threading.Event(), threading.Event()

    def blocked_catalog(store):
        started.set()
        assert release.wait(10), "Health request blocked behind catalog filesystem work"
        return [], []

    monkeypatch.setattr(compiler, "catalog", blocked_catalog)
    with TestClient(create_app(workspace=tmp_path / "jobs")) as client:
        with ThreadPoolExecutor(max_workers=2) as executor:
            pending = executor.submit(client.get, "/api/workbench/catalog")
            assert started.wait(5)
            try:
                response = executor.submit(client.get, "/api/app").result(timeout=5)
                assert response.status_code == 200
                assert not pending.done()
            finally:
                release.set()
            assert pending.result(timeout=5).status_code == 200
