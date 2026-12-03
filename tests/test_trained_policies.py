"""Completed training should be directly runnable with its saved native binding."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from test_model_releases import bundle as bundle
from test_model_releases import replace_metadata

from robogogogo.workbench.workflows import trained_policies as module
from robogogogo.workbench.workflows.api import create_app
from robogogogo.workbench.workflows.graph import templates
from robogogogo.workbench.workflows.trained_policies import TrainedPolicies, fingerprint


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def training(tmp_path):
    workspace = tmp_path / "workspace"
    root = workspace / "training/round-one"
    artifact = root / "stages/candidate-00-train/attempt-001/output"
    artifact.mkdir(parents=True)
    (artifact / "model.pth").write_bytes(b"Fixture weights, never executed as a model")
    write(
        artifact / "environment.json",
        {"env_metadata": {"env_name": "Lift", "env_kwargs": {"robots": ["Panda"]}}},
    )
    metadata = {
        "backend": "robomimic",
        "format": "robomimic-native",
        "checkpoint": "model.pth",
        "checkpoint_sha256": digest(artifact / "model.pth"),
        "environment": "environment.json",
        "environment_sha256": digest(artifact / "environment.json"),
    }
    write(artifact / "external-checkpoint.json", metadata)
    plan = {"backend_python": sys.executable, "steps": 100}
    plan["plan_sha256"] = fingerprint(plan)
    write(root / "plan.json", plan)
    report = {
        "schema": "roboagent-round-report-v1",
        "status": "completed",
        "plan_sha256": plan["plan_sha256"],
        "decision": {
            "retained": "parent",
            "candidates": [
                {
                    "id": "candidate-00",
                    "seed": 1,
                    "artifact": str(artifact),
                    "checkpoint_sha256": metadata["checkpoint_sha256"],
                    "decision": {"candidate_successes": 8, "paired_trials": 8},
                }
            ],
        },
        "stages": {
            "candidate-00-train": {
                "artifacts": {
                    str(artifact): {
                        "files": {
                            "external-checkpoint.json": {
                                "sha256": digest(artifact / "external-checkpoint.json")
                            }
                        }
                    }
                }
            }
        },
    }
    report["report_sha256"] = fingerprint(report)
    write(root / "report.json", report)
    return workspace, root, artifact


def library(workspace):
    return TrainedPolicies(workspace, checkout=workspace / "no-checkout")


def test_completed_candidates_are_discovered_even_when_parent_was_retained(training):
    workspace, _, _ = training
    value = library(workspace).list()
    assert value["warnings"] == []
    assert len(value["models"]) == 1
    model = value["models"][0]
    assert (model["name"], model["robots"], model["updates"], model["seed"]) == (
        "Lift · trained candidate 00",
        ["Panda"],
        100,
        1,
    )
    assert model["ready"] and not model["selected"]
    assert not any(k.startswith("_") for k in model)


@pytest.mark.parametrize(
    "change", ["incomplete", "weights", "environment", "report", "plan", "metadata"]
)
def test_partial_or_changed_training_cannot_be_opened(training, change):
    workspace, root, artifact = training
    lib = library(workspace)
    identity = lib.list()["models"][0]["id"]
    if change == "incomplete":
        report = json.loads((root / "report.json").read_text())
        report["status"] = "failed"
        write(root / "report.json", report)
    else:
        target = {
            "weights": artifact / "model.pth",
            "environment": artifact / "environment.json",
            "report": root / "report.json",
            "plan": root / "plan.json",
            "metadata": artifact / "external-checkpoint.json",
        }[change]
        target.write_text("{}")
    result = lib.list()
    assert not result["models"]
    with pytest.raises(KeyError):
        lib.workflow(identity)


def test_missing_native_runtime_is_visible_and_not_replaced(training):
    workspace, root, _ = training
    plan = json.loads((root / "plan.json").read_text())
    plan["backend_python"] = "/not-installed/python"
    plan["plan_sha256"] = fingerprint({k: v for k, v in plan.items() if k != "plan_sha256"})
    write(root / "plan.json", plan)
    report = json.loads((root / "report.json").read_text())
    report["plan_sha256"] = plan["plan_sha256"]
    report["report_sha256"] = fingerprint({k: v for k, v in report.items() if k != "report_sha256"})
    write(root / "report.json", report)
    lib = library(workspace)
    model = lib.list()["models"][0]
    assert not model["ready"]
    with pytest.raises(ValueError, match="runtime is unavailable"):
        lib.workflow(model["id"])


def test_open_uses_native_export_and_persists_binding_through_existing_api(training, monkeypatch):
    workspace, _, artifact = training
    graph = next(t["graph"] for t in templates() if t["id"] == "policy")
    calls = []

    def export(command, **kwargs):
        calls.append(command)
        write(Path(command[command.index("--output") + 1]), graph)
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(module.subprocess, "run", export)
    app = create_app(workspace=workspace / "jobs", checkout=workspace / "no-checkout")
    with TestClient(app) as client:
        models = client.get("/api/workbench/trained-policies").json()["models"]
        response = client.post(f"/api/workbench/trained-policies/{models[0]['id']}/open", json={})
        assert response.status_code == 200, response.text
        imported = response.json()
        assert imported["graph"]["name"] == "Lift · trained candidate 00"
        saved = client.get(f"/api/workbench/policies/{imported['id']}").json()
        assert saved["graph"] == imported["graph"]
        assert calls[0][calls[0].index("--artifact") + 1] == str(artifact)
        assert calls[0][0] == sys.executable


def test_export_timeout_is_actionable_and_never_starts_training(training, monkeypatch):
    workspace, _, _ = training

    def timeout(command, **kwargs):
        assert "train" not in command
        raise subprocess.TimeoutExpired(command, 60)

    monkeypatch.setattr(module.subprocess, "run", timeout)
    app = create_app(workspace=workspace / "jobs", checkout=workspace / "no-checkout")
    with TestClient(app) as client:
        model = client.get("/api/workbench/trained-policies").json()["models"][0]
        response = client.post(f"/api/workbench/trained-policies/{model['id']}/open", json={})
        assert response.status_code == 422 and "timed out" in response.json()["detail"]


def test_prepared_robopolicy_release_uses_its_embedded_environment(bundle, tmp_path):
    replace_metadata(bundle, "provenance.json", {"training_seed": 3})
    collection = tmp_path / "releases/model/0.1.0"
    collection.parent.mkdir(parents=True)
    bundle.rename(collection)
    bundle = collection
    lib = library(tmp_path / "workspace")
    lib.release_roots = [tmp_path / "releases"]
    model = lib.list()["models"][0]
    assert model["origin"] == "RoboPolicy" and model["seed"] == 3
    graph = lib.workflow(model["id"])["graph"]
    task = next(n for n in graph["nodes"] if n["type"] == "task")
    assert task["parameters"]["model_release"]["checkpoint"] == str(bundle)
    assert task["parameters"]["config"]["robots"] == ["Panda"]


def test_release_discovery_does_not_read_weights_and_execution_still_rejects_changes(
    bundle, tmp_path, monkeypatch
):
    from robogogogo.workbench.workflows.model_releases import fetch_release

    replace_metadata(bundle, "provenance.json", {"training_seed": 3})
    collection = tmp_path / "releases/model/0.1.0"
    collection.parent.mkdir(parents=True)
    bundle.rename(collection)
    bundle = collection
    lib = library(tmp_path / "workspace")
    lib.release_roots = [tmp_path / "releases"]
    original = Path.open

    def metadata_only(path, *args, **kwargs):
        if path.suffix == ".safetensors":
            pytest.fail("Browsing/opening a saved model must not read its weight tensors")
        return original(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", metadata_only)
        models = lib.list()["models"]
        assert len(models) == 1
        graph = lib.workflow(models[0]["id"])["graph"]
    parameters = next(n["parameters"] for n in graph["nodes"] if n["type"] == "policy")
    weight = bundle / "model.safetensors"
    before = weight.read_bytes()
    weight.write_bytes(b"x" * len(before))
    # Same-size corruption can remain undiscovered by the fast library scan;
    # it can never reach a simulation/policy process.
    with pytest.raises(ValueError, match="checksum changed"):
        fetch_release(tmp_path / "runtime", parameters)
    assert not list((tmp_path / "runtime").glob("models/releases/*/release.json"))
