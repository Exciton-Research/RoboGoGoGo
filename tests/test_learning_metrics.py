"""Research curves retain real interaction indices, bound reads and export raw records."""

import json

from fastapi.testclient import TestClient

from robogogogo.workbench.workflows import learning_metrics
from robogogogo.workbench.workflows.api import create_app
from robogogogo.workbench.workflows.graph import presets
from robogogogo.workbench.workflows.online_training import OnlineTrainingManager


def test_history_keeps_real_indices_missing_values_and_latest_duplicate(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps({"steps": 100, "train/actor_loss": -2, "updates": 0}),
                '{"steps":true,"train/actor_loss":9}',
                '{"steps":400,"train/actor_loss":NaN}',
                json.dumps({"steps": 1000, "train/actor_loss": 0}),
                json.dumps({"steps": 100, "train/actor_loss": -3}),
                '{"steps":',
            ]
        )
        + "\n"
    )
    original = path.read_bytes()
    result = learning_metrics.history(path)
    assert [r["steps"] for r in result["records"]] == [100, 400, 1000]
    assert result["records"][0]["train/actor_loss"] == -3
    assert "train/actor_loss" not in result["records"][1]
    assert result["records"][2]["train/actor_loss"] == 0
    assert result["skipped_records"] == 2
    assert result["first_step"] == 100 and result["last_step"] == 1000
    assert path.read_bytes() == original


def test_history_sampling_is_explicit_and_raw_snapshot_is_complete(tmp_path):
    path = tmp_path / "metrics.jsonl"
    lines = [
        json.dumps({"steps": i * 100, "train/critic_loss": i / 100}) + "\n" for i in range(1000)
    ]
    path.write_text("".join(lines))
    value = learning_metrics.history(path, 50)
    assert value["sampled"] and value["available_records"] == 1000
    assert len(value["records"]) == 50
    assert value["first_step"] == 0 and value["last_step"] == 99900
    chunks, size = learning_metrics.raw_snapshot(path)
    with path.open("a") as f:
        f.write('{"steps":100000}\n{"steps":')
    raw = b"".join(chunks)
    assert raw == "".join(lines).encode() and len(raw) == size
    chunks, size = learning_metrics.raw_snapshot(path)
    raw = b"".join(chunks)
    assert raw.endswith(b'{"steps":100000}\n') and len(raw) == size


def test_history_scan_bounds_are_disclosed(tmp_path, monkeypatch):
    path = tmp_path / "metrics.jsonl"
    path.write_text("".join(json.dumps({"steps": i}) + "\n" for i in range(500)))
    monkeypatch.setattr(learning_metrics, "MAX_BYTES", 1000)
    value = learning_metrics.history(path)
    assert value["truncated"] and value["first_step"] > 0 and value["last_step"] == 499
    assert learning_metrics.history(tmp_path / "missing")["records"] == []


def test_metric_api_is_read_only_and_rejects_unknown_runs_and_escaped_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(OnlineTrainingManager, "_run", lambda *args: None)
    app = create_app(workspace=tmp_path / "jobs")
    with TestClient(app) as client:
        preset = next(p for p in presets() if p["config"].get("robots") == ["Kinova3"])
        run = client.post(
            "/api/workbench/online-training",
            json={"preset": preset["id"], "steps": 1000, "workers": 1},
        ).json()
        prefix = f"/api/workbench/online-training/{run['id']}/metrics"
        assert client.get(prefix).json()["records"] == []
        path = app.state.online_training.metrics_path(run["id"])
        path.parent.mkdir(exist_ok=True)
        path.write_text('{"steps":100,"train/critic_loss":0.1}\n')
        assert client.get(prefix).json()["records"][0]["steps"] == 100
        assert client.get(prefix + "?max_points=10000").status_code == 422
        assert client.get(prefix + "/raw").content == path.read_bytes()
        assert client.get("/api/workbench/online-training/missing/metrics").status_code == 404
        assert client.get("/api/workbench/online-training/missing/metrics/raw").status_code == 404
        assert client.get("/api/workbench/jobs").json() == []
        assert client.get("/api/workbench/online-training").json()[0]["status"] == "queued"
        path.unlink()
        outside = tmp_path / "outside.jsonl"
        outside.write_text('{"steps":200}\n')
        path.symlink_to(outside)
        assert client.get(prefix).status_code == 422
        assert client.get(prefix + "/raw").status_code == 422
