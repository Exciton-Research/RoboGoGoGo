"""Matched experiments must retain errors, unknown outcomes and differing goals."""

import json

import pytest

from robogogogo.workbench.comparison import compare_runs, write_comparison


def run(tmp_path, name, *, goal=None, success=False, error=None, seed=0):
    path = tmp_path / name
    path.mkdir()
    summary = {
        "tasks": [{"backend": "fixture", "task": "task", "max_steps": 20, "kwargs": {}}],
        "seeds": [seed],
        "policy_instruction": goal,
        "episodes": [
            {
                "seed": seed,
                "steps": 20,
                "success": success,
                "error": error,
                "mean_inference_seconds": 0.01,
            }
        ],
    }
    (path / "summary.json").write_text(json.dumps(summary))
    return path


def test_matched_trials_keep_unknown_goal_success_and_error_denominators(tmp_path):
    a = run(tmp_path, "a", success=True)
    b = run(tmp_path, "b", success=None, error="failed inference")
    result = write_comparison([a, b], tmp_path / "report")
    assert result["matched_conditions"] is True
    assert result["runs"][0]["native_success_rate"] == 1
    assert result["runs"][1]["native_success_rate"] is None
    assert result["runs"][1]["errors"] == 1
    assert all(r["user_goal_success_rate"] is None for r in result["runs"])
    assert (tmp_path / "report/index.html").is_file()


def test_differing_goal_and_seed_is_descriptive_not_matched(tmp_path):
    result = compare_runs([run(tmp_path, "a", goal="a"), run(tmp_path, "b", goal="b", seed=1)])
    assert result["matched_conditions"] is False


def test_recorded_demo_is_not_a_new_policy_trial(tmp_path):
    path = tmp_path / "demo.json"
    path.write_text(json.dumps({"source": "bundled recorded sample", "episodes": []}))
    with pytest.raises(ValueError, match="replay"):
        compare_runs([path, path])


def test_comparison_api_does_not_silently_drop_selected_failed_or_active_runs(
    tmp_path, monkeypatch
):
    from fastapi.testclient import TestClient

    from robogogogo.workbench.workflows.api import create_app

    app = create_app(workspace=tmp_path / "jobs")
    with TestClient(app) as client:
        state = {"status": "failed", "name": "Failed before simulation", "graph": {"nodes": []}}
        monkeypatch.setattr(app.state.jobs, "get", lambda identity: state)
        response = client.post("/api/workbench/comparisons", json={"jobs": ["a", "b"]})
        assert response.status_code == 422
        assert "no saved trial summary" in response.json()["detail"]
        state["status"] = "running"
        response = client.post("/api/workbench/comparisons", json={"jobs": ["a", "b"]})
        assert response.status_code == 422
        assert "finish" in response.json()["detail"]
