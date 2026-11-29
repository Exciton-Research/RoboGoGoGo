"""Provider plans, credential boundaries and instruction execution."""

import json
import stat

import numpy as np
import pytest
from fastapi.testclient import TestClient

from robogogogo.workbench.contracts import EnvironmentSpec, Observation, TaskConfig
from robogogogo.workbench.plans import PlannedPolicy
from robogogogo.workbench.workflows.api import create_app
from robogogogo.workbench.workflows.connections import Connections
from robogogogo.workbench.workflows.graph import templates, validate_graph
from robogogogo.workbench.workflows.planning import generate


def test_credentials_stay_out_of_public_api_and_use_local_permissions(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    store = Connections(tmp_path / "settings/connections.json")
    store.update("openai", {"key": "test-credential", "model": "test-model"})
    assert "test-credential" not in json.dumps(store.public())
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600
    store.update("openai", {"key": "", "model": "other-model"})
    assert store.get("openai")["key"] == "test-credential"
    store.remove("openai")
    assert not store.get("openai")["key"]
    with TestClient(create_app(workspace=tmp_path / "jobs")) as client:
        value = client.put(
            "/api/workbench/connections/anthropic",
            json={"key": "test-credential", "model": "test-model"},
        )
        assert value.status_code == 200
        assert "test-credential" not in value.text
        assert client.delete("/api/workbench/connections/anthropic").status_code == 200


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_cloud_transports_preserve_goal_budget_and_usage_without_exposing_keys(tmp_path, provider):
    store = Connections(tmp_path / "connections.json")
    store.update(provider, {"key": "test-credential", "model": "test-model"})
    plan = {
        "steps": [
            {"instruction": "Reach the bowl", "steps": 3},
            {"instruction": "Place it on the plate", "steps": 7},
        ]
    }

    def transport(url, payload, headers, timeout):
        assert "test-credential" in json.dumps(headers)
        assert "test-credential" not in json.dumps(payload)
        assert timeout == 60
        if provider == "openai":
            assert payload["store"] is False
            return {
                "id": "test",
                "model": "test-model",
                "usage": {"input_tokens": 10},
                "output": [
                    {"type": "function_call", "name": "submit_plan", "arguments": json.dumps(plan)}
                ],
            }
        return {
            "id": "test",
            "model": "test-model",
            "usage": {"input_tokens": 10},
            "content": [{"type": "tool_use", "name": "submit_plan", "input": plan}],
        }

    result = generate(
        {"provider": provider, "budget": 10},
        "Move the bowl to the plate",
        {},
        {},
        store,
        transport=transport,
    )
    assert result["goal"] == "Move the bowl to the plate"
    assert result["usage"]["input_tokens"] == 10
    assert result["images_sent"] == 0
    assert "test-credential" not in json.dumps(result)
    with pytest.raises(ValueError, match="exceeds"):
        generate(
            {"provider": provider, "budget": 2}, "Move the bowl", {}, {}, store, transport=transport
        )


def test_invalid_planner_settings_and_missing_goals_fail_before_any_execution():
    graph = next(t["graph"] for t in templates() if t["id"] == "planned-policy")
    graph["nodes"][-1]["parameters"]["key"] = "must-not-be-in-a-workflow"
    with pytest.raises(ValueError, match="Connections"):
        validate_graph(graph)


def test_budgeted_plan_delivers_instruction_transitions_without_success_claims():
    spec = EnvironmentSpec(
        TaskConfig("fixture", "task", "native goal"), "test", ("x",), ("a",), (-1,), (1,), {}, {}
    )

    class Policy:
        def __init__(self):
            self.instructions = []

        def act(self, observation, *, instruction):
            self.instructions.append(instruction)
            return np.zeros(1)

    policy = Policy()
    wrapper = PlannedPolicy(
        policy,
        spec,
        {
            "schema": "robogogogo-plan-v1",
            "goal": "root goal",
            "steps": [{"instruction": "first", "steps": 2}, {"instruction": "second", "steps": 2}],
        },
    )
    for i in range(4):
        wrapper.act(Observation(np.zeros(1), {}, i), instruction="native goal")
    assert policy.instructions == ["first", "first", "second", "second"]
    assert wrapper.metadata["effective_instruction"] == "root goal"
    assert "no subtask-success" in wrapper.metadata["plan_transition"]


def test_manual_multiline_plan_preserves_order_and_total_budget(tmp_path):
    result = generate(
        {
            "provider": "manual",
            "budget": 5,
            "sequence": "Reach the bowl\nPlace the bowl on the plate",
        },
        "Move the bowl",
        {},
        {},
        Connections(tmp_path / "connections.json"),
    )
    assert [step["instruction"] for step in result["steps"]] == [
        "Reach the bowl",
        "Place the bowl on the plate",
    ]
    assert [step["steps"] for step in result["steps"]] == [3, 2]


def test_planner_only_job_executes_without_installing_simulators(tmp_path, monkeypatch):
    import time

    from robogogogo.workbench.workflows.jobs import JobManager

    graph = {
        "schema": "robogogogo-workflow-v1",
        "name": "Plan only",
        "nodes": [
            {"id": "goal", "type": "goal", "parameters": {"text": "Move the bowl"}},
            {
                "id": "plan",
                "type": "planner",
                "parameters": {
                    "provider": "manual",
                    "sequence": "Reach the bowl\nPlace it on the plate",
                    "budget": 10,
                },
            },
        ],
        "edges": [
            {"source": "goal", "source_port": "goal", "target": "plan", "target_port": "goal"}
        ],
    }
    manager = JobManager(tmp_path / "jobs")
    monkeypatch.setattr(
        manager,
        "_ensure_runtime",
        lambda *args: pytest.fail("Planning must not install a simulator"),
    )
    try:
        job = manager.submit(graph)
        for _ in range(100):
            job = manager.get(job["id"])
            if job["status"] not in ("queued", "running"):
                break
            time.sleep(0.02)
        assert job["status"] == "succeeded", job
        artifact = job["nodes"]["plan"]["artifacts"][0]
        plan = json.loads((manager.root / job["id"] / artifact["path"]).read_text())
        assert len(plan["steps"]) == 2
    finally:
        manager.close()


def test_cloud_credentials_fail_before_any_native_environment_or_download(tmp_path, monkeypatch):
    from robogogogo.workbench.workflows.jobs import JobManager

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    graph = next(t["graph"] for t in templates() if t["id"] == "planned-policy")
    next(n for n in graph["nodes"] if n["type"] == "planner")["parameters"]["provider"] = "openai"
    manager = JobManager(tmp_path / "jobs")
    try:
        with pytest.raises(ValueError, match="Connections"):
            manager.submit(graph)
        assert not manager.list()
    finally:
        manager.close()


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_provider_json_and_auth_over_real_local_http(tmp_path, monkeypatch, provider):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    from robogogogo.workbench.workflows.connections import PROVIDERS

    captured = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            captured.append((self.path, dict(self.headers), body))
            plan = {"steps": [{"instruction": "Move the bowl", "steps": 10}]}
            response = {"model": "test-model", "usage": {"input_tokens": 7}}
            response.update(
                {
                    "output": [
                        {
                            "type": "function_call",
                            "name": "submit_plan",
                            "arguments": json.dumps(plan),
                        }
                    ]
                }
                if provider == "openai"
                else {"content": [{"type": "tool_use", "name": "submit_plan", "input": plan}]}
            )
            payload = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = Thread(target=server.serve_forever, daemon=True)
    worker.start()
    monkeypatch.setitem(
        PROVIDERS[provider], "url", f"http://127.0.0.1:{server.server_port}/planner"
    )
    store = Connections(tmp_path / "connections.json")
    store.update(provider, {"key": "test-credential", "model": "test-model"})
    try:
        result = generate({"provider": provider, "budget": 10}, "Move the bowl", {}, {}, store)
        assert result["usage"]["input_tokens"] == 7
        assert len(captured) == 1
        headers = {k.lower(): v for k, v in captured[0][1].items()}
        assert (
            headers["authorization"] == "Bearer test-credential"
            if provider == "openai"
            else headers["x-api-key"] == "test-credential"
        )
        assert "test-credential" not in json.dumps(captured[0][2])
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=2)
