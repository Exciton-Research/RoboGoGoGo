"""The trained assembly policy keeps its exact state/robot/controller contract."""

from dataclasses import replace

import numpy as np
import pytest

from robogogogo.workbench.diffusion_toolhang import STATE_NAMES, native_action, validate_config
from robogogogo.workbench.workflows.graph import task_config, templates, validate_graph
from robogogogo.workbench.workflows.jobs import task_runtime
from robogogogo.workbench.workflows.models import compatible_policy_recipes, recipe


def test_trained_toolhang_starter_has_exact_contract_and_keeps_400_step_default():
    config = task_config({"preset": "panda-toolhang-policy"})
    validate_config(config)
    assert task_runtime(config) == "diffusion-toolhang"
    assert len(STATE_NAMES) == len(set(STATE_NAMES)) == 53
    assert "object.frame_assembled" in STATE_NAMES
    assert "object.tool_on_frame" in STATE_NAMES
    graph = next(t["graph"] for t in templates() if t["id"] == "diffusion-toolhang")
    validate_graph(graph)
    rollout = next(n for n in graph["nodes"] if n["type"] == "rollout")
    assert rollout["parameters"] == {"steps": 400, "seeds": [100001]}
    assert compatible_policy_recipes(config) == ["diffusion-toolhang"]


@pytest.mark.parametrize(
    "change",
    [
        {"robots": ("Sawyer",)},
        {"control_hz": 10},
        {"task": "Lift"},
        {"kwargs": {"policy_profile": "diffusion-toolhang"}},
    ],
)
def test_toolhang_rejects_wrong_embodiment_timing_task_or_observation_profile(change):
    with pytest.raises(ValueError, match="requires its Panda"):
        validate_config(replace(task_config({"preset": "panda-toolhang-policy"}), **change))


def test_sawyer_toolhang_is_not_advertised_as_having_the_panda_policy():
    assert compatible_policy_recipes(task_config({"preset": "sawyer-tool-hang"})) == []
    with pytest.raises(ValueError, match="pinned"):
        recipe({"recipe": "diffusion-toolhang", "repository": "other/model"})


def test_absolute_action_conversion_preserves_pose_and_rotation_handedness():
    # First two rows of a +90-degree Z rotation, following PyTorch3D's convention.
    value = native_action([0.2, -0.1, 0.9, 0, -1, 0, 1, 0, 0, 1.2])
    np.testing.assert_allclose(value, [0.2, -0.1, 0.9, 0, 0, np.pi / 2, 1], atol=1e-7)
    with pytest.raises(ValueError, match="Degenerate"):
        native_action([0] * 10)


def test_rotation_conversion_preserves_the_publishers_float32_arithmetic():
    # Golden values from the publisher's float32 Gram-Schmidt/rotation path.
    # Promoting the inputs to float64 changes these targets and the rollout.
    value = np.array([0.2, -0.1, 0.9, 1, 0.2, -0.3, 0.4, 1, 0.6, 0.5], dtype=np.float32)
    np.testing.assert_allclose(
        native_action(value)[3:6],
        [-0.652862982636444, -0.3406654797333478, -0.08997734777190744],
        rtol=0,
        atol=1e-12,
    )


def test_catalog_exposes_policy_availability_without_executing_a_workflow(tmp_path):
    from fastapi.testclient import TestClient

    from robogogogo.workbench.workflows.api import create_app

    with TestClient(create_app(workspace=tmp_path / "jobs")) as client:
        catalog = client.get("/api/workbench/catalog").json()
        scenes = {p["id"]: p for p in catalog["presets"]}
        assert scenes["sawyer-tool-hang"]["compatible_policy_recipes"] == []
        assert scenes["panda-toolhang-policy"]["compatible_policy_recipes"] == [
            "diffusion-toolhang"
        ]
        assert client.get("/api/workbench/jobs").json() == []
