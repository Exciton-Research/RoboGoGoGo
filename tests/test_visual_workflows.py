"""Workflow validation, actual portable-data execution, lifecycle and local API."""

import copy
import json
import time

import pytest

from robogogogo.workbench.workflows.graph import templates, validate_graph
from robogogogo.workbench.workflows.jobs import JobManager


def wait(manager, identity, *, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = manager.get(identity)
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.02)
    pytest.fail(f"Workflow {identity} did not finish within {timeout}s: {job['status']}")


@pytest.mark.parametrize("template", templates(), ids=lambda t: t["id"])
def test_templates_have_valid_typed_execution_order(template):
    graph, order = validate_graph(template["graph"])
    for edge in graph["edges"]:
        assert order.index(edge["source"]) < order.index(edge["target"])


@pytest.mark.parametrize(
    "failure", ["missing", "wrong-port", "duplicate-port", "unknown", "bad-seed", "unsafe-id"]
)
def test_invalid_graphs_fail_before_execution(failure):
    graph = copy.deepcopy(templates()[1]["graph"])
    if failure == "missing":
        graph["edges"].pop()
    elif failure == "wrong-port":
        graph["edges"][0]["source_port"] = "policy"
    elif failure == "duplicate-port":
        graph["edges"].append({**graph["edges"][0], "id": "duplicate"})
    elif failure == "unknown":
        graph["nodes"][0]["type"] = "arbitrary-code"
    elif failure == "bad-seed":
        graph["nodes"][2]["parameters"]["seeds"] = [0, 0]
    else:
        graph["nodes"][0]["id"] = "../outside"
    with pytest.raises(ValueError):
        validate_graph(graph)


def test_sample_runs_without_installing_simulators_and_survives_restart(tmp_path, monkeypatch):
    manager = JobManager(tmp_path / "jobs")
    monkeypatch.setattr(
        manager, "_ensure_runtime", lambda *a: pytest.fail("Sample must not install a simulator")
    )
    try:
        submitted = manager.submit(templates()[0]["graph"])
        job = wait(manager, submitted["id"])
        assert job["status"] == "succeeded"
        artifact = job["nodes"]["inspect"]["artifacts"][0]
        assert artifact["kind"] == "report"
        report = (manager.root / job["id"] / artifact["path"]).read_text()
        assert "data:image/png;base64," in report
        assert '"source": "bundled recorded sample"' in report
    finally:
        manager.close()
    restored = JobManager(tmp_path / "jobs")
    try:
        assert restored.get(job["id"])["status"] == "succeeded"
    finally:
        restored.close()


def test_failure_blocks_dependents_and_retains_error(tmp_path, monkeypatch):
    manager = JobManager(tmp_path / "jobs")
    execute = manager._execute

    def broken(identity, node, inputs, folder):
        if node["type"] == "sample":
            raise RuntimeError("An asset is missing")
        return execute(identity, node, inputs, folder)

    monkeypatch.setattr(manager, "_execute", broken)
    try:
        job = wait(manager, manager.submit(templates()[0]["graph"])["id"])
        assert job["status"] == "failed"
        assert job["nodes"]["sample"]["message"] == "An asset is missing"
        assert job["nodes"]["inspect"]["status"] == "blocked"
    finally:
        manager.close()


def test_cancel_kills_only_the_job_process_and_marks_downstream(tmp_path, monkeypatch):
    import sys

    manager = JobManager(tmp_path / "jobs")

    def slow(identity, node, inputs, folder):
        manager._command(
            identity,
            node["id"],
            [sys.executable, "-c", "import time; time.sleep(100)"],
            "Slow test",
        )

    monkeypatch.setattr(manager, "_execute", slow)
    try:
        identity = manager.submit(templates()[0]["graph"])["id"]
        for _ in range(200):
            if identity in manager.processes:
                break
            time.sleep(0.01)
        assert identity in manager.processes
        manager.cancel(identity)
        job = wait(manager, identity)
        assert job["status"] == "cancelled"
        assert all(row["status"] == "cancelled" for row in job["nodes"].values())
    finally:
        manager.close()


def test_single_workspace_lease_prevents_two_servers(tmp_path):
    manager = JobManager(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="already"):
            JobManager(tmp_path)
    finally:
        manager.close()


def test_api_runs_and_serves_only_registered_artifacts(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from robogogogo.workbench.workflows.api import create_app

    with TestClient(create_app(workspace=tmp_path)) as client:
        assert client.get("/api/workbench/catalog").status_code == 200
        assert client.post("/api/workbench/jobs", json={"schema": "wrong"}).status_code == 422
        assert (
            client.post(
                "/api/workbench/jobs",
                json=templates()[0]["graph"],
                headers={"Origin": "https://untrusted.example"},
            ).status_code
            == 403
        )
        assert client.post("/api/workbench/jobs", content="x").status_code == 415
        assert (
            client.post(
                "/api/workbench/jobs",
                content=" " * (1024 * 1024 + 1),
                headers={"Content-Type": "application/json"},
            ).status_code
            == 413
        )
        response = client.post("/api/workbench/jobs", json=templates()[0]["graph"])
        assert response.status_code == 202
        job = wait(client.app.state.jobs, response.json()["id"])
        artifact = job["nodes"]["inspect"]["artifacts"][0]
        assert client.get(artifact["url"]).status_code == 200
        assert client.get(f"/api/workbench/jobs/{job['id']}/artifacts/job.json").status_code == 404
        assert client.get("/api/workbench/jobs/does-not-exist").status_code == 404
        assert client.get(f"/api/workbench/jobs/{job['id']}/log").json() == {"text": ""}
        policy_log = tmp_path / job["id"] / "simulate/run/task-000-seed-0-policy.log"
        policy_log.parent.mkdir(parents=True)
        policy_log.write_text("Checkpoint failed to load: missing model weights")
        assert (
            "missing model weights"
            in client.get(f"/api/workbench/jobs/{job['id']}/log").json()["text"]
        )


def test_interrupted_run_is_visible_after_restart(tmp_path):
    root = tmp_path / ("a" * 32)
    root.mkdir()
    job = dict(id=root.name, status="running", created_at=0, nodes={"one": dict(status="running")})
    (root / "job.json").write_text(json.dumps(job))
    manager = JobManager(tmp_path)
    try:
        assert manager.get(root.name)["status"] == "interrupted"
        assert manager.get(root.name)["nodes"]["one"]["status"] == "interrupted"
    finally:
        manager.close()


def test_job_submission_idempotency_preserves_one_run_and_rejects_other_graphs(tmp_path):
    from uuid import uuid4

    from fastapi.testclient import TestClient

    from robogogogo.workbench.workflows.api import create_app

    identity = uuid4().hex
    graph = copy.deepcopy(templates()[0]["graph"])
    with TestClient(create_app(workspace=tmp_path / "jobs")) as client:
        headers = {"Idempotency-Key": identity}
        first = client.post("/api/workbench/jobs", json=graph, headers=headers)
        repeated = client.post("/api/workbench/jobs", json=graph, headers=headers)
        assert first.status_code == repeated.status_code == 202
        assert first.json()["id"] == repeated.json()["id"] == identity
        assert len(client.get("/api/workbench/jobs").json()) == 1
        graph["name"] = "Different workflow"
        assert client.post("/api/workbench/jobs", json=graph, headers=headers).status_code == 422
        assert (
            client.post(
                "/api/workbench/jobs", json=graph, headers={"Idempotency-Key": "../invalid"}
            ).status_code
            == 422
        )
        assert wait(client.app.state.jobs, identity)["status"] == "succeeded"


def test_source_update_requires_restart_before_installing_new_workflows(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from robogogogo.packages import builtins
    from robogogogo.workbench.workflows import api

    original = builtins.model_recipes
    changed = copy.deepcopy(original())
    changed[0]["revision"] = "updated-on-disk-after-server-start"
    with TestClient(api.create_app(workspace=tmp_path / "jobs")) as client:
        monkeypatch.setattr(builtins, "model_recipes", lambda: changed)
        response = client.get("/api/workbench/catalog")
        assert response.status_code == 503
        assert "restart RoboGoGoGo" in response.json()["detail"]
        assert not (tmp_path / "packages").exists()
        # A clean start reads the same recipes as the rest of the process.
        monkeypatch.setattr(builtins, "model_recipes", original)
        response = client.get("/api/workbench/catalog")
        assert response.status_code == 200
        assert {"sb3-panda-push", "sb3-panda-pick-place"} <= {
            model["id"] for model in response.json()["models"]
        }
