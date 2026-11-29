"""A user model environment can consume native observations through the bridge."""

import os
import sys

import numpy as np

from robogogogo.workbench.contracts import EnvironmentSpec, Observation, TaskConfig
from robogogogo.workbench.policies import ProcessPolicy


def test_separate_model_process_receives_goal_state_images_and_seed(tmp_path, monkeypatch):
    (tmp_path / "custom_test_policy.py").write_text("""import numpy as np
class Policy:
    metadata = {"family": "integration-fixture", "uses_instruction": True}
    def act(self, observation, *, instruction):
        assert instruction == "Move the bowl"
        assert observation.images["front"].shape == (8, 8, 3)
        return np.array([observation.state[0] * .5])
def build(spec, seed):
    assert seed == 7
    print("Model logs must go to stderr")
    return Policy()
""")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    spec = EnvironmentSpec(
        TaskConfig("fixture", "task", "native goal"),
        "test",
        ("x",),
        ("a",),
        (-1,),
        (1,),
        {},
        {"front": (8, 8, 3)},
    )
    with (tmp_path / "stderr.log").open("w") as log:
        policy = ProcessPolicy(
            [
                sys.executable,
                "-m",
                "robogogogo.workbench.policy_process",
                "--factory",
                "custom_test_policy:build",
            ],
            spec,
            seed=7,
            timeout=10,
            stderr=log,
        )
        try:
            action = policy.act(
                Observation(np.array([0.5]), {"front": np.zeros((8, 8, 3), np.uint8)}, 0),
                instruction="Move the bowl",
            )
            np.testing.assert_array_equal(action, [0.25])
            assert policy.metadata["family"] == "integration-fixture"
        finally:
            policy.close()
    assert "Model logs must go to stderr" in (tmp_path / "stderr.log").read_text()
