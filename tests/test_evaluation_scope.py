"""Native task feedback must not become an unsupported goal-following claim."""

import json

import pytest

from robogogogo.workbench.comparison import write_comparison
from robogogogo.workbench.evaluation import evaluation_scope


@pytest.mark.parametrize("policy", ["motion", "random", "zero"])
def test_baselines_are_not_language_following_trials(policy):
    scope = evaluation_scope(
        policy=policy, instruction="Place cube", native_instruction="Place cube"
    )
    assert scope["purpose"] == "baseline"
    assert "does not follow language" in scope["label"]


def test_runtime_metadata_and_normalized_instruction_are_authoritative():
    assert evaluation_scope(runtime={"uses_instruction": False})["purpose"] == "baseline"
    scope = evaluation_scope(
        runtime={"effective_instruction": "  Place  THE cube "}, native_instruction="place the cube"
    )
    assert scope["instruction_matches_native_task"] is True
    scope = evaluation_scope(
        runtime={"effective_instruction": "Open the drawer"}, native_instruction="Place the cube"
    )
    assert scope["instruction_matches_native_task"] is False
    assert "not independently evaluated" in scope["label"]


def test_comparison_keeps_raw_native_failure_and_custom_goal_unknown(tmp_path):
    paths = []
    for name, policy, goal in [
        ("baseline", "motion", "Place cube"),
        ("vla", "openvla", "Open drawer"),
    ]:
        path = tmp_path / name
        path.mkdir()
        (path / "summary.json").write_text(
            json.dumps(
                {
                    "policy": policy,
                    "policy_instruction": goal,
                    "tasks": [{"instruction": "Place cube", "max_steps": 400}],
                    "seeds": [0],
                    "episodes": [{"seed": 0, "steps": 400, "success": False, "error": None}],
                }
            )
        )
        paths.append(path)
    result = write_comparison(paths, tmp_path / "comparison")
    baseline, custom = result["runs"]
    assert baseline["evaluation_scopes"][0]["purpose"] == "baseline"
    assert custom["native_success_rate"] == 0
    assert custom["user_goal_success_rate"] is None
    assert custom["evaluation_scopes"][0]["instruction_matches_native_task"] is False
    document = (tmp_path / "comparison/index.html").read_text()
    assert "does not follow language" in document
    assert "not independently evaluated" in document
