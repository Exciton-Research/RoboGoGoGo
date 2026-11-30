"""The reference Panda is one native environment using the shared Gym adapter."""

import copy
import os
from dataclasses import replace

import numpy as np
import pytest

from robogogogo.workbench.backends import make_environment
from robogogogo.workbench.contracts import EnvironmentSpec, Observation
from robogogogo.workbench.policies import make_policy
from robogogogo.workbench.workflows.graph import task_config, templates, validate_graph

NATIVE = os.environ.get("ROBOGOGOGO_TEST_BACKEND") == "panda"


def test_panda_config_is_a_regular_environment_and_does_not_claim_libero_policy_support():
    config = task_config({"preset": "panda-tabletop"})
    assert config.backend == "gymnasium" and config.max_steps == 400
    assert config.kwargs["success_key"] == "success"
    graph = copy.deepcopy(next(t["graph"] for t in templates() if t["id"] == "vla"))
    next(n for n in graph["nodes"] if n["type"] == "task")["parameters"] = {
        "config": config.to_dict()
    }
    with pytest.raises(ValueError, match="requires LIBERO"):
        validate_graph(graph)


def test_absolute_joint_motion_references_named_robot_measurements_instead_of_zero_targets():
    config = task_config({"preset": "panda-tabletop"})
    spec = EnvironmentSpec(
        config,
        "fixture",
        ("finger_left", "joint1", "finger_right"),
        ("joint1", "gripper"),
        (-3.0, 0.0),
        (3.0, 0.08),
        {
            "representation": "joint_position_targets",
            "reference_state": [["joint1"], ["finger_left", "finger_right"]],
        },
        {},
    )
    controller = make_policy("motion", spec, seed=0)
    action = controller.act(
        Observation(np.array([0.04, -2.0, 0.04], np.float32), {}, 0), instruction="Any goal"
    )
    assert action[0] < -1.8 and 0.06 <= action[1] <= 0.08
    missing = replace(spec, state_names=("unknown0", "unknown1", "unknown2"))
    with pytest.raises(ValueError, match="reference_state"):
        make_policy("motion", missing, seed=0)


@pytest.mark.skipif(not NATIVE, reason="Requires MuJoCo and cached Panda assets")
def test_native_panda_reset_rgb_seed_control_contract_and_physics_time():
    config = replace(task_config({"preset": "panda-tabletop"}), max_steps=3)
    env = make_environment(config)
    try:
        obs = env.reset(0)
        again = env.reset(0)
        np.testing.assert_array_equal(obs.state, again.state)
        np.testing.assert_array_equal(obs.images["overhead"], again.images["overhead"])
        assert len(env.spec.action_names) == 8 and len(env.spec.state_names) == 34
        assert env.spec.action_semantics["units"] == ["rad"] * 7 + ["m"]
        assert env.spec.camera_shapes == {"overhead": (144, 240, 3), "wrist": (144, 240, 3)}
        assert all("block" not in name and "target" not in name for name in env.spec.state_names)
        different = env.reset(5)
        assert not np.array_equal(obs.images["overhead"], different.images["overhead"])
        controller = make_policy("motion", env.spec, seed=5)
        for _ in range(3):
            result = env.step(controller.act(different, instruction=config.instruction))
            different = result.observation
        assert different.timestamp == 0.15 and result.truncated and result.success is False
        assert env.env.unwrapped.data.time > 0.15
        with pytest.raises(RuntimeError, match="Reset"):
            env.step(np.zeros(8))
    finally:
        env.close()


@pytest.mark.skipif(not NATIVE, reason="Requires MuJoCo and cached Panda assets")
def test_native_contract_rejects_falsely_declared_osc_controls_and_supports_reordered_state():
    config = task_config({"preset": "panda-tabletop"})
    with pytest.raises(ValueError, match="disagree"):
        make_environment(
            replace(
                config,
                kwargs={**config.kwargs, "action_semantics": {"representation": "eef_delta"}},
            )
        )
    env = make_environment(
        replace(
            config, kwargs={**config.kwargs, "state_keys": ["time", "proprio", "previous_action"]}
        )
    )
    try:
        obs = env.reset(0)
        controller = make_policy("motion", env.spec, seed=0)
        assert controller.act(obs, instruction=config.instruction)[3] < -1.8
    finally:
        env.close()
