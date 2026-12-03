"""Stopped native checkpoints open without inventing evaluation or exporting replay."""

import copy
import json

import pytest
from fastapi.testclient import TestClient
from robogogogo_sdk.model_releases import digest
from robogogogo_sdk.online import RUNTIME, environment_contract, fingerprint

from robogogogo.workbench.workflows.api import create_app
from robogogogo.workbench.workflows.graph import presets
from robogogogo.workbench.workflows.online_checkpoints import checkpoint_workflow
from robogogogo.workbench.workflows.online_training import OnlineTrainingManager


def checkpoint(work, config):
    folder = work / "checkpoints/saved"
    folder.mkdir(parents=True)
    config = copy.deepcopy(config)
    from robogogogo_sdk.physics import settings

    config.setdefault("kwargs", {}).setdefault("physics", {"observations": False})
    config["kwargs"]["physics"] = settings(config["kwargs"]["physics"])
    config["kwargs"].update(state_mode="object", reset_mode="reuse")
    config["kwargs"].setdefault("reward_shaping", True)
    spec = {
        "config": copy.deepcopy(config),
        "state_names": ["eef.x"],
        "action_names": ["eef.dx"],
        "action_low": [-1],
        "action_high": [1],
        "action_semantics": {"units": "normalized"},
    }
    definition = {
        "schema": "robogogogo-online-environment-v1",
        "profile": "sb3-sac-state-v1",
        "environment_spec": spec,
        "task_config": copy.deepcopy(config),
        "contract_sha256": fingerprint(environment_contract(spec)),
        "runtime_versions": RUNTIME,
        "observation_kind": "state",
    }
    (folder / "model.safetensors").write_bytes(b"unit fixture, not executed")
    for name, value in [
        ("environment.json", definition),
        ("actor.json", {"algorithm": "sac"}),
        ("normalization.json", {"enabled": False}),
    ]:
        (folder / name).write_text(json.dumps(value))
    receipt = {
        "schema": "robopolicy-online-checkpoint-v1",
        "steps": 800,
        "files": {p.name: digest(p) for p in folder.iterdir()},
    }
    (folder / "checkpoint.json").write_text(json.dumps(receipt))
    (work / "latest.json").write_text(
        json.dumps(
            {"checkpoint": "checkpoints/saved", "sha256": digest(folder / "checkpoint.json")}
        )
    )
    return folder


def test_stopped_checkpoint_open_keeps_robot_weights_runtime_and_original_training(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(OnlineTrainingManager, "_run", lambda *args: None)
    app = create_app(workspace=tmp_path / "jobs")
    with TestClient(app) as client:
        preset = next(p for p in presets() if p["config"].get("robots") == ["Kinova3"])
        run = client.post(
            "/api/workbench/online-training",
            json={"preset": preset["id"], "steps": 1000, "workers": 1},
        ).json()
        identity = run["id"]
        folder = checkpoint(
            tmp_path / "learning" / identity / "work", run["request"]["environment"]
        )
        client.post(f"/api/workbench/online-training/{identity}/cancel", json={})
        before = {p.name: p.read_bytes() for p in folder.iterdir()}
        response = client.post(f"/api/workbench/online-training/{identity}/open", json={})
        assert response.status_code == 200, response.text
        data = response.json()
        graph = data["graph"]
        policy = next(n for n in graph["nodes"] if n["type"] == "policy")
        assert policy["parameters"]["kind"] == "process"
        assert policy["parameters"]["adapter"] == "sb3-online"
        assert policy["parameters"]["command"][-2:] == [
            "--checkpoint-sha256",
            digest(folder / "checkpoint.json"),
        ]
        task = next(n for n in graph["nodes"] if n["type"] == "task")
        assert task["parameters"]["config"]["robots"] == ["Kinova3"]
        assert task["parameters"]["native_policy_adapter"] == "sb3-online"
        assert data["checkpoint"]["steps"] == 800
        assert client.get(f"/api/workbench/policies/{data['id']}").json()["graph"] == graph
        assert client.get("/api/workbench/jobs").json() == []
        detail = client.get(f"/api/workbench/online-training/{identity}").json()
        assert detail["status"] == "cancelled" and detail["final_evaluation"] is None
        assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
        (folder / "model.safetensors").write_bytes(b"changed")
        assert (
            client.post(f"/api/workbench/online-training/{identity}/open", json={}).status_code
            == 422
        )


def test_checkpoint_workflow_rejects_changed_robot_and_receipt(tmp_path):
    config = copy.deepcopy(
        next(p for p in presets() if p["config"].get("robots") == ["Kinova3"])["config"]
    )
    folder = checkpoint(tmp_path, config)
    request = {"environment": copy.deepcopy(config), "eval_seeds": [200000], "algorithm": "sac"}
    request["environment"]["robots"] = ["Panda"]
    with pytest.raises(ValueError, match="differs"):
        checkpoint_workflow(tmp_path, request, tmp_path / "python", "unit")
    (folder / "checkpoint.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        checkpoint_workflow(tmp_path, request, tmp_path / "python", "unit")
