"""Portable workflow validation and execution share the GUI job engine."""

import copy

import pytest
from fastapi.testclient import TestClient

from robogogogo.workbench.workflow_run import run_workflow
from robogogogo.workbench.workflows.api import create_app
from robogogogo.workbench.workflows.graph import presets, templates
from robogogogo.workbench.workflows.jobs import JobManager


def test_check_mode_does_not_install_or_start_an_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "robogogogo.workbench.workflow_run.JobManager",
        lambda *a, **k: pytest.fail("Check mode must not create a job manager"),
    )
    graph = next(t["graph"] for t in templates() if t["id"] == "vla")
    assert run_workflow(graph, workspace=tmp_path / "unused", check=True)["valid"]
    assert not (tmp_path / "unused").exists()


def test_offline_recorded_graph_executes_and_workspace_lease_is_released(tmp_path):
    graph = next(t["graph"] for t in templates() if t["id"] == "sample")
    result = run_workflow(graph, workspace=tmp_path)
    assert result["status"] == "succeeded"
    artifact = result["nodes"]["inspect"]["artifacts"][0]
    assert (tmp_path / "jobs" / result["id"] / artifact["path"]).is_file()
    manager = JobManager(tmp_path / "jobs")
    manager.close()


def test_failed_submission_releases_its_workspace(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    graph = copy.deepcopy(next(t["graph"] for t in templates() if t["id"] == "planned-policy"))
    next(n for n in graph["nodes"] if n["type"] == "planner")["parameters"]["provider"] = "openai"
    with pytest.raises(ValueError, match="Connections"):
        run_workflow(graph, workspace=tmp_path)
    manager = JobManager(tmp_path / "jobs")
    manager.close()


def test_environment_import_api_normalizes_configs_without_setup(tmp_path, monkeypatch):
    app = create_app(workspace=tmp_path / "jobs")
    with TestClient(app) as client:
        monkeypatch.setattr(
            app.state.jobs, "_ensure_runtime", lambda *a: pytest.fail("Import must not install")
        )
        config = next(p["config"] for p in presets() if p["id"] == "panda-tabletop")
        for value in (config, {"config": config, "name": "My Panda"}):
            response = client.post("/api/workbench/environment-config", json=value)
            assert response.status_code == 200
            assert response.json()["task"] == config["task"]
        for value in ([], {}, {"backend": "missing"}):
            assert client.post("/api/workbench/environment-config", json=value).status_code == 422
        assert (
            client.post(
                "/api/workbench/environment-config",
                content="{",
                headers={"content-type": "application/json"},
            ).status_code
            == 422
        )
        assert app.state.jobs.list() == []
