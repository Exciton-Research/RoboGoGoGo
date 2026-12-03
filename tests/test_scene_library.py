"""Library integrity, task-specific downloads and native selected-object provenance."""

import json
import os
import sys
from dataclasses import replace
from importlib.resources import files
from types import SimpleNamespace

import numpy as np
import pytest

from robogogogo.workbench.contracts import TaskConfig
from robogogogo.workbench.workflows.graph import presets


def test_library_assets_reference_runnable_presets_and_actual_previews():
    resource = files("robogogogo.workbench.workflows")
    assets = json.loads(resource.joinpath("scene-assets.json").read_text())
    asset_ids = {row["id"] for row in assets}
    assert len(asset_ids) == len(assets)
    assert len({row["id"] for row in presets()}) == len(presets())
    used = set()
    for scene in presets():
        config = TaskConfig.from_dict(scene["config"])
        assert scene["category"] and scene["requirements"]
        assert set(scene["assets"]) <= asset_ids
        used.update(scene["assets"])
        if config.cameras and config.backend != "raisim":
            assert (
                resource.joinpath("previews", scene["id"] + ".jpg")
                .read_bytes()
                .startswith(b"\xff\xd8")
            )
    assert used == asset_ids


def test_scene_library_catalog_does_not_import_simulators(tmp_path):
    from fastapi.testclient import TestClient

    from robogogogo.workbench.workflows.api import create_app

    with TestClient(create_app(workspace=tmp_path)) as client:
        result = client.get("/api/workbench/catalog")
        assert result.status_code == 200
        value = result.json()
        assert {item["id"] for item in value["presets"]} == {item["id"] for item in presets()}
        assert len(value["assets"]) == 27
        assert not {"mani_skill", "robosuite", "robocasa"} & sys.modules.keys()


def test_task_assets_are_prepared_in_addition_to_robot_assets(monkeypatch):
    from robogogogo.workbench.workflows.prepare import maniskill_asset_ids

    registry = {"PickSingleYCB-v1": SimpleNamespace(asset_download_ids=["ycb"])}
    monkeypatch.setitem(
        sys.modules, "mani_skill.utils.registration", SimpleNamespace(REGISTERED_ENVS=registry)
    )
    assert maniskill_asset_ids("PickSingleYCB-v1", ["fetch", "fetch"]) == ["fetch", "ycb"]
    with pytest.raises(ValueError, match="Unknown ManiSkill task"):
        maniskill_asset_ids("missing", ["fetch"])


@pytest.mark.parametrize("ids", [[], ["a", "a"], "banana", [5]])
def test_invalid_ycb_selections_reject_before_importing_native_runtime(ids):
    from robogogogo.workbench.maniskill_backend import selected_ycb_task

    with pytest.raises(ValueError, match="asset_ids"):
        selected_ycb_task(ids)


@pytest.mark.skipif(
    os.environ.get("ROBOGOGOGO_TEST_BACKEND") != "maniskill",
    reason="Requires native ManiSkill and YCB assets",
)
def test_ycb_selection_seed_and_instruction_match_actual_loaded_geometry():
    from robogogogo.workbench.backends import make_environment
    from robogogogo.workbench.maniskill_backend import _numpy

    config = TaskConfig.from_dict(
        next(row["config"] for row in presets() if row["id"] == "ycb-banana")
    )
    env = make_environment(replace(config, max_steps=2, camera_size=(64, 64)))
    try:
        first = env.reset(0)
        assert env.spec.task_metadata["asset_ids"] == ["011_banana"]
        assert "banana" in env.spec.config.instruction
        assert env.env.unwrapped._objs[0].get_first_collision_mesh() is not None
        second = env.reset(0)
        np.testing.assert_allclose(first.state, second.state, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(first.images["base_camera"], second.images["base_camera"])
        result = env.step(np.zeros(len(env.spec.action_names)))
        assert result.observation.timestamp == 0.05
        assert bool(_numpy(env.env.unwrapped.agent.robot.get_qpos()).size)
    finally:
        env.close()


def test_object_selection_overrides_presets_and_can_return_to_seeded_sampling():
    from robogogogo.workbench.workflows.graph import task_config

    selected = task_config({"preset": "ycb-banana", "asset_ids": ["025_mug"]})
    assert selected.kwargs["asset_ids"] == ["025_mug"]
    random = task_config({"preset": "ycb-banana", "asset_ids": []})
    assert "asset_ids" not in random.kwargs
    with pytest.raises(ValueError, match="supported YCB"):
        task_config({"preset": "panda-ycb", "asset_ids": ["not-a-real-model"]})
    with pytest.raises(ValueError, match="requires"):
        task_config({"preset": "ur5e-lift", "asset_ids": ["025_mug"]})


def test_checkout_installer_source_does_not_depend_on_editable_metadata(tmp_path):
    from robogogogo.workbench.workflows.jobs import JobManager

    checkout = tmp_path / "my checkout"
    checkout.mkdir()
    manager = JobManager(tmp_path / "jobs", checkout=checkout)
    try:
        assert manager.package_source == checkout.as_uri()
    finally:
        manager.close()
