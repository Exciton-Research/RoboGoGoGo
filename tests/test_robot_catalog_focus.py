"""The active robot catalog excludes toy control tasks and retired drone adapters."""

import pytest

from robogogogo.workbench.backends import BUILTINS
from robogogogo.workbench.contracts import TaskConfig
from robogogogo.workbench.metaworld_backend import MetaWorldEnvironment
from robogogogo.workbench.runtime_status import RUNTIMES
from robogogogo.workbench.simulator_catalog import simulator_catalog
from robogogogo.workbench.workflows.graph import presets


def test_active_scenes_exclude_drones_and_abstract_control_benchmarks(tmp_path):
    assert "pybullet-drones" not in BUILTINS and "pybullet-drones" not in RUNTIMES
    rows = presets()
    assert len(rows) == 120
    assert not any(
        p["config"]["backend"] == "pybullet-drones"
        or p["config"]["task"] in {"Pendulum-v1", "CartpoleBalance", "CartpoleSwingUp"}
        or p["config"]["task"].startswith("PointMaze_")
        for p in rows
    )
    assert all(
        p["config"]["task"].split("/")[0]
        in {"cheetah", "hopper", "humanoid", "humanoid_CMU", "quadruped", "walker"}
        for p in rows
        if p["config"]["backend"] == "dm-control"
    )
    catalog = simulator_catalog(tmp_path)
    scenes = [s for backend in catalog["simulators"] for s in backend["scenes"]]
    assert len(scenes) == 120
    assert {s["category"] for s in scenes} == {"arms", "dexterity", "mobile-manipulation", "legged"}
    assert all(
        s["category"] == "arms"
        for b in catalog["simulators"]
        if b["id"] == "metaworld"
        for s in b["scenes"]
    )


def test_metaworld_camera_choice_is_explicit_before_native_framework_imports():
    config = TaskConfig(
        backend="metaworld",
        task="button-press-topdown-v3",
        instruction="Press the button.",
        robots=("Sawyer",),
        kwargs={"camera_orientation": "sideways"},
    )
    with pytest.raises(ValueError, match="upright or native"):
        MetaWorldEnvironment(config)
    assert (
        MetaWorldEnvironment(TaskConfig.from_dict({**config.to_dict(), "kwargs": {}})).orientation
        == "upright"
    )
    assert (
        MetaWorldEnvironment(
            TaskConfig.from_dict({**config.to_dict(), "kwargs": {"camera_orientation": "native"}})
        ).orientation
        == "native"
    )
