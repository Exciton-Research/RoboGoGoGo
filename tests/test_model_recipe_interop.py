"""Recipe compatibility changes preprocessing, never robot identity or task goals."""

import copy

import pytest

from robogogogo.workbench.workflows.graph import task_config, templates, validate_graph
from robogogogo.workbench.workflows.models import RECIPES, model_config, validate_pair


def test_three_real_checkpoint_families_have_explicit_preprocessing_contracts():
    assert len({r["family"] for r in RECIPES}) >= 3
    original = task_config({"preset": "openvla-libero"})
    for recipe in RECIPES:
        config = model_config(original, recipe)
        assert (config.task, config.robots, config.instruction) == (
            original.task,
            original.robots,
            original.instruction,
        )
        validate_pair(recipe, config)
        with pytest.raises(ValueError, match="requires"):
            validate_pair(recipe, task_config({"preset": "ur5e-lift"}))


def test_smolvla_cannot_silently_use_openvla_observation_preprocessing():
    recipe = next(r for r in RECIPES if r["architecture"] == "smolvla")
    with pytest.raises(ValueError, match="state_mode"):
        validate_pair(recipe, task_config({"preset": "openvla-libero"}))


def test_explicit_wrong_adapter_profile_is_rejected():
    graph = copy.deepcopy(next(t["graph"] for t in templates() if t["id"] == "smolvla-libero"))
    next(n for n in graph["nodes"] if n["type"] == "adapter")["parameters"]["profile"] = (
        "openvla-libero"
    )
    with pytest.raises(ValueError, match="profile"):
        validate_graph(graph)


def test_planner_can_run_without_initializing_a_simulator():
    graph = {
        "schema": "robogogogo-workflow-v1",
        "name": "Plan only",
        "nodes": [
            {"id": "goal", "type": "goal", "parameters": {"text": "Pick up the bowl"}},
            {"id": "plan", "type": "planner", "parameters": {"provider": "manual", "budget": 20}},
        ],
        "edges": [
            {"source": "goal", "source_port": "goal", "target": "plan", "target_port": "goal"}
        ],
    }
    graph, order = validate_graph(graph)
    assert order == ["goal", "plan"]


def test_explicit_transfer_allows_a_declared_second_backend_but_not_silent_pairing():
    recipe = next(r for r in RECIPES if r["architecture"] == "smolvla")
    original = task_config({"preset": "panda-transfer"})
    config = model_config(original, recipe, experimental_transfer=True)
    with pytest.raises(ValueError, match="requires"):
        validate_pair(recipe, config)
    validate_pair({**recipe, "experimental_transfer": True}, config)
    graph = next(t["graph"] for t in templates() if t["id"] == "smolvla-transfer")
    validate_graph(graph)
    assert config.kwargs["policy_profile"] == "libero-osc"


def test_eef_state_uses_semantic_pose_and_fingers_not_an_arbitrary_vector():
    import numpy as np

    from robogogogo.workbench.contracts import eef_state

    raw = {
        "robot0_eef_pos": [1, 2, 3],
        "robot0_eef_quat": [0, 0, 0, 1],
        "robot0_gripper_qpos": [0.02, 0.03],
    }
    np.testing.assert_allclose(eef_state(raw), [1, 2, 3, 0, 0, 0, 0.02, 0.03])
    raw["robot0_gripper_qpos"] = [0.1]
    with pytest.raises(ValueError, match="Panda"):
        eef_state(raw)
