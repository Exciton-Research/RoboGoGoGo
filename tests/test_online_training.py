"""Learning job API validation, queueing and restart recovery do not run a simulator."""

import copy
import json

import pytest
from fastapi.testclient import TestClient
from robogogogo_sdk.model_releases import digest

from robogogogo.workbench.workflows.api import create_app
from robogogogo.workbench.workflows.graph import presets
from robogogogo.workbench.workflows.online_training import OnlineTrainingManager


def selected():
    return next(p for p in presets() if p["config"].get("robots") == ["Kinova3"])


def test_online_api_queues_valid_native_task_without_demonstrations(tmp_path, monkeypatch):
    monkeypatch.setattr(OnlineTrainingManager, "_run", lambda self, identity: None)
    with TestClient(create_app(workspace=tmp_path / "workspace/jobs")) as client:
        request = {"preset": selected()["id"], "steps": 1000, "workers": 2}
        response = client.post("/api/workbench/online-training", json=request)
        assert response.status_code == 202, response.text
        run = response.json()
        identity = run["id"]
        assert run["request"]["environment"]["robots"] == ["Kinova3"]
        assert run["status"] == "queued" and run["can_resume"] is False
        assert client.get("/api/workbench/online-training").json()[0]["id"] == identity
        assert (
            client.post(
                f"/api/workbench/online-training/{identity}/resume", json={"steps": 2000}
            ).status_code
            == 422
        )
        stopped = client.post(f"/api/workbench/online-training/{identity}/cancel", json={})
        assert stopped.json()["status"] == "cancelled"
        assert client.get("/api/workbench/jobs").json() == []
        assert not (tmp_path / "workspace/environments").exists()


@pytest.mark.parametrize(
    "change",
    [
        {"steps": -1},
        {"workers": 32},
        {"unknown": True},
        {"her": True},
        {"environment": {"backend": "dm-control", "task": "cheetah/run"}},
    ],
)
def test_invalid_online_api_request_starts_no_work(tmp_path, monkeypatch, change):
    monkeypatch.setattr(
        OnlineTrainingManager, "_run", lambda *a: pytest.fail("No worker may start")
    )
    request = {
        "environment": copy.deepcopy(selected()["config"]),
        "steps": 1000,
        "workers": 2,
        **change,
    }
    with TestClient(create_app(workspace=tmp_path / "workspace/jobs")) as client:
        result = client.post("/api/workbench/online-training", json=request)
        assert result.status_code == 422, result.text
        assert client.get("/api/workbench/online-training").json() == []


def test_online_recovery_preserves_worker_files_and_rejects_changed_resume_receipt(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(OnlineTrainingManager, "_run", lambda *a: None)
    manager = OnlineTrainingManager(tmp_path)
    run = manager.submit({"preset": selected()["id"], "steps": 1000, "workers": 1})
    manager.close()
    root = tmp_path / "learning" / run["id"]
    value = json.loads((root / "status.json").read_text())
    value["status"] = "running"
    (root / "status.json").write_text(json.dumps(value))
    work = root / "work"
    checkpoint = work / "checkpoints/step-000000100"
    checkpoint.mkdir(parents=True)
    receipt = checkpoint / "checkpoint.json"
    receipt.write_text(json.dumps({"steps": 100}))
    latest = {"checkpoint": "checkpoints/step-000000100", "sha256": digest(receipt)}
    (work / "latest.json").write_text(json.dumps(latest))
    (work / "retained.marker").write_bytes(b"preserved training evidence")
    recovered = OnlineTrainingManager(tmp_path)
    try:
        assert recovered.get(run["id"])["status"] == "interrupted"
        assert (work / "retained.marker").read_bytes() == b"preserved training evidence"
        receipt.write_text(json.dumps({"steps": 101}))
        with pytest.raises(ValueError, match="receipt changed"):
            recovered.resume(run["id"], 2000)
        assert len(recovered.list()) == 1
    finally:
        recovered.close()


def test_online_goal_state_meaning_does_not_depend_on_json_object_order():
    import numpy as np

    from robogogogo.workbench.sac_policy import SACActor

    actor = object.__new__(SACActor)
    actor.definition = {
        "observation_kind": "goal",
        "environment_spec": {"state_names": [f"state_{i}" for i in range(7)]},
        "goal_shapes": {"desired_goal": [2], "achieved_goal": [2], "observation": [3]},
    }
    observation = actor.observation([1, 2, 3, 4, 5, 6, 7])
    np.testing.assert_array_equal(observation["observation"], [1, 2, 3])
    np.testing.assert_array_equal(observation["achieved_goal"], [4, 5])
    np.testing.assert_array_equal(observation["desired_goal"], [6, 7])
