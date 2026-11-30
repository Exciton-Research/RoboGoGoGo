import hashlib
import json
import sys
import types

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from robogogogo.environments.robomimic import RobomimicEnv
from robogogogo.workbench.contracts import TaskConfig
from robogogogo.workbench.workflows.jobs import task_runtime


def test_native_environment_uses_declared_state_control_and_success(tmp_path, monkeypatch):
    definition = {
        "schema": "robopolicy-robomimic-environment-v1",
        "runtime_versions": {},
        "shape_metadata": {"all_shapes": {"object": [2], "robot0.q": [2]}, "ac_dim": 2},
        "observation_modalities": {"low_dim": ["object", "robot0.q"], "rgb": []},
        "instruction": "Native task",
        "observation_scope": "Includes privileged object state",
        "env_metadata": {
            "env_name": "Task",
            "env_kwargs": {"control_freq": 20, "controller_configs": {"type": "native"}},
        },
    }
    file = tmp_path / "environment.json"
    file.write_text(json.dumps(definition))
    digest = hashlib.sha256(file.read_bytes()).hexdigest()

    class Native:
        def __init__(self):
            self.steps = 0
            self.env = types.SimpleNamespace(
                action_spec=(np.array([-1.0, -1.0]), np.array([1.0, 1.0])), close=lambda: None
            )

        def reset(self):
            return {"object": np.array([0.1, 0.2]), "robot0.q": np.array([0.3, 0.4])}

        def step(self, action):
            self.steps += 1
            return self.reset(), 1.0, False, {}

        def is_success(self):
            return {"task": self.steps == 1}

        def render(self, **kwargs):
            return np.zeros((64, 64, 3), dtype=np.uint8)

    utilities = types.ModuleType("robomimic.utils")
    utilities.env_utils = types.SimpleNamespace(create_env_from_metadata=lambda *a, **k: Native())
    utilities.obs_utils = types.SimpleNamespace(
        initialize_obs_modality_mapping_from_dict=lambda *a: None
    )
    monkeypatch.setitem(sys.modules, "robomimic", types.ModuleType("robomimic"))
    monkeypatch.setitem(sys.modules, "robomimic.utils", utilities)
    env = RobomimicEnv(definition=file, definition_sha256=digest, width=64, height=64)
    try:
        observation, _ = env.reset(seed=3)
        np.testing.assert_allclose(observation["state"], [0.1, 0.2, 0.3, 0.4])
        assert env.workbench_spec["task_metadata"]["state_keys"] == ["object", "robot0.q"]
        _, _, terminated, truncated, info = env.step(np.zeros(2))
        assert terminated and not truncated and info["success"]
    finally:
        env.close()
    file.write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        RobomimicEnv(definition=file, definition_sha256=digest)


def test_native_robomimic_task_selects_isolated_runtime():
    config = TaskConfig(
        "gymnasium", "robogogogo.environments.robomimic:RoboGoGoGoRobomimic-v0", "task"
    )
    assert task_runtime(config) == "robomimic"
