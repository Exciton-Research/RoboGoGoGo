"""Motion checks produce bounded controls without claiming language following."""

from dataclasses import replace

import numpy as np
import pytest
from test_workbench import observation, spec

from robogogogo.workbench.policies import make_policy
from robogogogo.workbench.workflows.graph import templates, validate_graph


@pytest.mark.parametrize("dimensions", [1, 6, 7, 14, 22])
def test_motion_check_changes_actions_with_time_and_honors_native_bounds(dimensions):
    contract = replace(
        spec(dimensions),
        action_low=tuple([-0.3] * dimensions),
        action_high=tuple([0.7] * dimensions),
    )
    controller = make_policy("motion", contract, seed=0)
    actions = [
        controller.act(observation(contract, step), instruction="An arbitrary goal.")
        for step in range(100)
    ]
    actions = np.asarray(actions)
    assert actions.shape == (100, dimensions)
    assert np.max(np.abs(actions)) > 0.01
    assert np.ptp(actions, axis=0).min() > 0.1
    assert np.all(actions >= contract.action_low) and np.all(actions <= contract.action_high)
    assert controller.metadata["uses_instruction"] is False
    np.testing.assert_array_equal(
        controller.act(observation(contract, 1), instruction="Goal one."),
        controller.act(observation(contract, 1), instruction="A different goal."),
    )


def test_new_robot_workflows_move_by_default_and_keep_goal_connection():
    graph = next(template["graph"] for template in templates() if template["id"] == "policy")
    assert (
        next(node for node in graph["nodes"] if node["type"] == "policy")["parameters"]["kind"]
        == "motion"
    )
    validate_graph(graph)


def test_zero_baseline_remains_explicit_and_still_sends_zero():
    contract = spec()
    controller = make_policy("zero", contract, seed=0)
    np.testing.assert_array_equal(
        controller.act(observation(contract, 0), instruction="Move!"), [0, 0, 0]
    )
    assert controller.metadata == {"family": "zero-baseline", "uses_instruction": False}
