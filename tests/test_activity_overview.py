"""Live totals must include old active work without reading private training artifacts."""

from fastapi.testclient import TestClient

from robogogogo.workbench.workflows.api import create_app
from robogogogo.workbench.workflows.online_training import OnlineTrainingManager


def test_activity_counts_all_history_and_never_reads_checkpoint_or_log_details(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        OnlineTrainingManager,
        "get",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("Activity must not load training details")
        ),
    )
    app = create_app(workspace=tmp_path / "jobs")
    with TestClient(app) as client:
        assert client.get("/api/workbench/activity").json() == {
            "workflows": {"total": 0, "statuses": {}, "active": []},
            "training": {"total": 0, "statuses": {}, "active": []},
        }
        # The normal history endpoints are capped at 100. An older live job must
        # still be counted and directly reachable from the status overview.
        with app.state.jobs.lock:
            app.state.jobs.jobs.update(
                {str(i): {"id": str(i), "status": "succeeded"} for i in range(120)}
            )
            app.state.jobs.jobs["older-live"] = {"id": "older-live", "status": "running"}
            app.state.jobs.jobs["waiting"] = {"id": "waiting", "status": "queued"}
        with app.state.online_training.lock:
            app.state.online_training.values.update(
                {
                    "learning": {
                        "id": "learning",
                        "status": "running",
                        "request": {"environment": {"robots": ["Kinova3"], "task": "PickPlace"}},
                    },
                    "setup": {"id": "setup", "status": "setting_up"},
                    "saving": {"id": "saving", "status": "exporting"},
                    "stopping": {"id": "stopping", "status": "cancelling"},
                    "failure": {"id": "failure", "status": "failed"},
                }
            )
        try:
            result = client.get("/api/workbench/activity").json()
            assert result["workflows"]["total"] == 122
            assert result["workflows"]["statuses"] == {"succeeded": 120, "running": 1, "queued": 1}
            assert {r["id"] for r in result["workflows"]["active"]} == {"older-live", "waiting"}
            assert result["training"]["total"] == 5
            assert (
                next(v for v in result["training"]["active"] if v["id"] == "learning")["name"]
                == "Kinova3 · PickPlace"
            )
            assert {r["status"] for r in result["training"]["active"]} == {
                "running",
                "setting_up",
                "exporting",
                "cancelling",
            }
        finally:
            # Avoid shutdown interpreting these synthetic records as real jobs.
            app.state.jobs.jobs.clear()
            app.state.online_training.values.clear()
