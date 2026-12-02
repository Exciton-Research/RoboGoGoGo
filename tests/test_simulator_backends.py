"""Native backend catalog, lazy discovery and setup failures stay explicit."""

import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

from robogogogo.workbench.backends import BUILTINS
from robogogogo.workbench.contracts import TaskConfig
from robogogogo.workbench.raisim_backend import RaiSimEnvironment
from robogogogo.workbench.runtime_status import RUNTIMES, runtime_python
from robogogogo.workbench.workflows.api import create_app
from robogogogo.workbench.workflows.graph import presets, task_config
from robogogogo.workbench.workflows.jobs import task_runtime
from robogogogo.workbench.workflows.models import compatible_policy_recipes

NEW = {
    "raisim",
    "genesis",
    "dm-control",
    "metaworld",
    "gym-robotics",
    "playground",
    "pybullet-drones",
}


def test_simulator_discovery_does_not_import_any_physics_or_learning_framework():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from robogogogo.workbench.simulator_catalog import SIMULATORS; "
            "from robogogogo.workbench.backends import providers; providers(); "
            "assert not {'genesis','dm_control','metaworld','gymnasium_robotics','raisimpy','torch','mujoco'} & sys.modules.keys()",
        ],
        check=True,
    )


def test_native_scenes_have_runtime_bindings_without_claiming_learned_policies():
    assert NEW <= BUILTINS.keys() and NEW <= RUNTIMES.keys()
    counts = {}
    for scene in presets():
        backend = scene["config"]["backend"]
        if backend not in NEW:
            continue
        config = task_config({"preset": scene["id"]})
        assert task_runtime(config) == backend
        assert compatible_policy_recipes(config) == []
        assert config.max_steps == 400 and config.camera_size == (320, 480)
        counts[backend] = counts.get(backend, 0) + 1
    assert counts == {
        "dm-control": 42,
        "metaworld": 50,
        "gym-robotics": 11,
        "genesis": 1,
        "pybullet-drones": 2,
        "playground": 4,
        "raisim": 1,
    }


def test_simulator_catalog_is_read_only_and_does_not_seed_packages(tmp_path):
    with TestClient(create_app(workspace=tmp_path / "jobs")) as client:
        response = client.get("/api/workbench/simulators")
        assert response.status_code == 200
        rows = {item["id"]: item for item in response.json()["simulators"]}
        assert NEW <= rows.keys()
        assert rows["raisim"]["setup_state"] == "sdk_required"
        assert "activation" in rows["raisim"]["requirements"]
        assert len(rows["metaworld"]["scenes"]) == 50
        assert all(x["preview_available"] for x in rows["metaworld"]["scenes"])
    assert not (tmp_path / "packages").exists()


def test_raisim_requires_user_activation_before_importing_native_sdk(tmp_path, monkeypatch):
    from robogogogo.workbench import raisim_backend

    monkeypatch.setattr(raisim_backend, "activation_key", lambda: tmp_path / "missing.raisim")
    env = RaiSimEnvironment(
        TaskConfig(
            backend="raisim",
            task="ANYmalJointTorque-v1",
            instruction="Inspect native dynamics.",
            robots=("ANYmal",),
            cameras=("scene",),
        )
    )
    with pytest.raises(RuntimeError, match="licensed SDK"):
        env.reset(0)
    env.close()
    assert "raisimpy" not in sys.modules
    assert not list(tmp_path.iterdir())


def test_raisim_external_interpreter_selection_is_explicit(tmp_path, monkeypatch):
    python = tmp_path / "sdk-python"
    monkeypatch.setenv("ROBOGOGOGO_RAISIM_PYTHON", str(python))
    assert runtime_python(tmp_path, None, "raisim") == (str(python), "external")


def test_changed_bundle_inventory_requires_restart_without_rewriting_packages(
    tmp_path, monkeypatch
):
    from robogogogo.packages import builtins

    original = builtins.entries
    entries = list(original())
    extra = tmp_path / "new-source-package"
    extra.mkdir()
    (extra / "package.json").write_text("{}")
    app = create_app(workspace=tmp_path / "workspace/jobs")
    with TestClient(app) as client:
        assert client.get("/api/workbench/catalog").status_code == 200
        objects = tmp_path / "workspace/packages/objects"
        before = {p.name for p in objects.iterdir()}
        monkeypatch.setattr(
            builtins, "entries", lambda: iter([*entries, (extra, {"id": "example/new-source"})])
        )
        response = client.get("/api/workbench/catalog")
        assert response.status_code == 503
        assert "content changed" in response.json()["detail"]
        assert {p.name for p in objects.iterdir()} == before
