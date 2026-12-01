"""Reopenable links preserve exact drafts without running or validating a complete graph."""

import copy
import json

import pytest
from fastapi.testclient import TestClient

from robogogogo.workbench.workflows.api import create_app
from robogogogo.workbench.workflows.drafts import load_draft, save_draft
from robogogogo.workbench.workflows.graph import templates


def test_snapshot_is_immutable_and_preserves_incomplete_editing_state(tmp_path):
    graph = copy.deepcopy(templates()[0]["graph"])
    graph["edges"] = []
    identity = save_draft(tmp_path, graph)["id"]
    target = tmp_path / "drafts" / f"{identity}.json"
    stamp = target.stat().st_mtime_ns
    assert save_draft(tmp_path, graph)["id"] == identity
    assert target.stat().st_mtime_ns == stamp
    assert load_draft(tmp_path, identity)["graph"] == graph
    graph["name"] += " edited"
    assert save_draft(tmp_path, graph)["id"] != identity
    assert load_draft(tmp_path, identity)["graph"]["name"] != graph["name"]


def test_draft_api_roundtrip_never_creates_a_run(tmp_path):
    with TestClient(create_app(workspace=tmp_path / "jobs")) as client:
        graph = copy.deepcopy(templates()[0]["graph"])
        graph["nodes"][0]["parameters"]["custom"] = {"seed": 42, "camera": "wrist"}
        result = client.post("/api/workbench/drafts", json=graph)
        assert result.status_code == 200
        identity = result.json()["id"]
        assert client.get(f"/api/workbench/drafts/{identity}").json()["graph"] == graph
        assert client.get("/api/workbench/jobs").json() == []
        assert client.post("/api/workbench/drafts", json={"schema": "unknown"}).status_code == 422
        assert client.get("/api/workbench/drafts/" + "f" * 64).status_code == 404
        assert not (tmp_path / "environments").exists()


def test_draft_load_rejects_path_escape_and_corrupt_snapshots(tmp_path):
    with pytest.raises(ValueError, match="identity"):
        load_draft(tmp_path, "../outside")
    identity = save_draft(tmp_path, templates()[0]["graph"])["id"]
    (tmp_path / "drafts" / f"{identity}.json").write_text(json.dumps({"changed": True}))
    with pytest.raises(ValueError, match="content"):
        load_draft(tmp_path, identity)
