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
    assert len(rows) == 101
    assert not any(
        p["config"]["backend"] in {"pybullet-drones", "dm-control", "raisim"}
        or p["config"]["task"] in {"Pendulum-v1", "CartpoleBalance", "CartpoleSwingUp"}
        or p["config"]["task"].startswith(("PointMaze_", "AntMaze_"))
        for p in rows
    )
    catalog = simulator_catalog(tmp_path)
    assert not {"dm-control", "raisim"} & {b["id"] for b in catalog["simulators"]}
    scenes = [s for backend in catalog["simulators"] for s in backend["scenes"]]
    assert len(scenes) == 101
    assert {s["category"] for s in scenes} == {"arms", "dexterity", "mobile-manipulation"}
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
