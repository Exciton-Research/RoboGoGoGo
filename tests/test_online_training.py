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


def test_model_based_api_queues_separate_validated_algorithm(tmp_path, monkeypatch):
    monkeypatch.setattr(OnlineTrainingManager, "_run", lambda *args: None)
    with TestClient(create_app(workspace=tmp_path / "workspace/jobs")) as client:
        result = client.post(
            "/api/workbench/online-training",
            json={"algorithm": "tdmpc2", "preset": selected()["id"], "workers": 1, "steps": 1000},
        )
        assert result.status_code == 202, result.text
        assert result.json()["request"]["schema"] == "robopolicy-model-based-request-v1"
        bad = client.post(
            "/api/workbench/online-training",
            json={"algorithm": "tdmpc2", "preset": selected()["id"], "workers": 4, "steps": 1000},
        )
        assert bad.status_code == 422


def test_physical_evaluation_keeps_model_runtime_binding_and_declares_conditions(
    tmp_path, monkeypatch
):
    from robogogogo.workbench.workflows.evaluations import plan_evaluation

    manager = OnlineTrainingManager(tmp_path)
    monkeypatch.setattr(OnlineTrainingManager, "_run", lambda *args: None)
    run = manager.submit({"preset": selected()["id"], "steps": 1000, "workers": 1})
    # Ordinary native graph, with the learned release reference that selects its runtime.
    graph = {
        "schema": "robogogogo-workflow-v1",
        "name": "physical test",
        "nodes": [
            {
                "id": "task",
                "type": "task",
                "parameters": {
                    "config": copy.deepcopy(selected()["config"]),
                    "model_release": {
                        "source": "local",
                        "checkpoint": "/not-executed",
                        "release_sha256": "a" * 64,
                        "max_gb": 2,
                    },
                },
            },
            {"id": "goal", "type": "goal", "parameters": {"text": "Sort groceries"}},
            {"id": "policy", "type": "policy", "parameters": {"kind": "zero"}},
            {"id": "run", "type": "rollout", "parameters": {"steps": 400, "seeds": [0]}},
        ],
        "edges": [
            {"source": "task", "source_port": "task", "target": "run", "target_port": "task"},
            {"source": "policy", "source_port": "policy", "target": "run", "target_port": "policy"},
            {"source": "goal", "source_port": "goal", "target": "policy", "target_port": "goal"},
        ],
    }
    monkeypatch.setattr(manager, "workflow", lambda identity: {"graph": graph})
    try:
        specification = manager.physical_evaluation(run["id"])
        plan = plan_evaluation(specification)
        assert plan["expected_trials"] == 9
        assert [e["id"] for e in specification["environments"]] == ["nominal", "heavy", "slippery"]
        for cell in plan["cells"]:
            task = next(n for n in cell["graph"]["nodes"] if n["type"] == "task")
            assert task["parameters"]["model_release"]["checkpoint"] == "/not-executed"
            assert not task["parameters"]["config"]["cameras"]
    finally:
        manager.close()


def test_detail_reports_actual_evaluations_and_saved_checkpoint_steps(tmp_path, monkeypatch):
    monkeypatch.setattr(OnlineTrainingManager, "_run", lambda *args: None)
    with TestClient(create_app(workspace=tmp_path / "jobs")) as client:
        run = client.post(
            "/api/workbench/online-training",
            json={"preset": selected()["id"], "steps": 1024, "workers": 1, "eval_seeds": [200000]},
        ).json()
        work = tmp_path / "learning" / run["id"] / "work"
        checkpoint = work / "checkpoints/saved"
        checkpoint.mkdir(parents=True)
        receipt = checkpoint / "checkpoint.json"
        receipt.write_text(json.dumps({"steps": 1012}))
        (work / "latest.json").write_text(
            json.dumps({"checkpoint": "checkpoints/saved", "sha256": digest(receipt)})
        )
        report = {
            "schema": "robopolicy-native-evaluation-v1",
            "status": "completed",
            "requested_seeds": [200000],
            "trials": [{"seed": 200000, "status": "completed", "success": False}],
            "successes": 0,
            "mean_return": 0.5,
        }
        (work / "baseline.json").write_text(json.dumps(report))
        report["trials"][0]["success"] = True
        report.update(successes=1, mean_return=2.5)
        (work / "evaluation.json").write_text(json.dumps(report))
        value = client.get(f"/api/workbench/online-training/{run['id']}").json()
        assert value["baseline_evaluation"]["successes"] == 0
        assert value["final_evaluation"]["successes"] == 1
        assert value["final_evaluation"]["trials"] == 1
        assert value["checkpoint_steps"] == 1012
        assert not value["evidence_warnings"]
        assert "baseline_evaluation" not in client.get("/api/workbench/online-training").json()[0]


def test_partial_evaluation_and_changed_receipt_are_not_presented_as_valid_results(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(OnlineTrainingManager, "_run", lambda *args: None)
    with TestClient(create_app(workspace=tmp_path / "jobs")) as client:
        run = client.post(
            "/api/workbench/online-training",
            json={
                "preset": selected()["id"],
                "steps": 1024,
                "workers": 1,
                "eval_seeds": [200000, 200001],
            },
        ).json()
        work = tmp_path / "learning" / run["id"] / "work"
        (work / "checkpoints/saved").mkdir(parents=True)
        (work / "checkpoints/saved/checkpoint.json").write_text(json.dumps({"steps": 1000}))
        (work / "latest.json").write_text(
            json.dumps({"checkpoint": "checkpoints/saved", "sha256": "a" * 64})
        )
        report = {
            "schema": "robopolicy-native-evaluation-v1",
            "status": "completed",
            "requested_seeds": [200000, 200001],
            "trials": [{"seed": 200000, "status": "completed", "success": True}],
            "successes": 1,
            "mean_return": 1.0,
        }
        (work / "evaluation.json").write_text(json.dumps(report))
        value = client.get(f"/api/workbench/online-training/{run['id']}").json()
        assert value["final_evaluation"] is None and value["checkpoint_steps"] is None
        assert value["can_resume"] is False and len(value["evidence_warnings"]) == 2
