"""Extension discovery stays inert; native checks retain honest, immutable evidence."""

import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from robogogogo.workbench import adapter_check, backends
from robogogogo.workbench.contracts import TaskConfig
from robogogogo.workbench.episodes import Episode
from robogogogo.workbench.integrations import integration_catalog
from robogogogo.workbench.workflows.api import create_app
from robogogogo.workbench.workflows.graph import task_config
from robogogogo.workbench.workflows.jobs import JobManager


def entry(name="example-pendulum", factory=None):
    return SimpleNamespace(
        name=name,
        value="example_adapter:create_environment",
        dist=SimpleNamespace(metadata={"Name": "example-adapter"}, version="0.1.0", requires=[]),
        load=lambda: factory or pytest.fail("Discovery must not import plugin code"),
    )


def config(backend="gymnasium"):
    return TaskConfig(
        backend,
        "Pendulum-v1",
        "Balance the pendulum.",
        max_steps=8,
        kwargs={"action_semantics": {"representation": "motor torque", "units": ["N m"]}},
    )


def register(monkeypatch, *entries):
    monkeypatch.setattr(backends.metadata, "entry_points", lambda **kw: entries)


def test_discovery_and_api_inspect_distribution_without_loading_plugin(tmp_path, monkeypatch):
    register(monkeypatch, entry())
    with TestClient(create_app(workspace=tmp_path / "jobs")) as client:
        response = client.get("/api/workbench/integrations")
    assert response.status_code == 200
    data = response.json()
    plugin = next(r for r in data["integrations"] if r["id"] == "environment:example-pendulum")
    assert plugin["level"] == "inspectable"
    assert plugin["distribution"] == {"name": "example-adapter", "version": "0.1.0"}
    assert plugin["runtime"] == "application"
    assert set(data["levels"]) == {"listed", "inspectable", "runnable", "validated"}
    assert (
        task_config({"config": config("example-pendulum").to_dict()}).backend == "example-pendulum"
    )
    with JobManagerForTest(tmp_path / "second") as manager:
        assert manager.python("example-pendulum") == sys.executable
        with pytest.raises(ValueError, match="Install the environment adapter"):
            manager.python("not-installed")


class JobManagerForTest(JobManager):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


@pytest.mark.parametrize(
    "names", [("duplicate", "duplicate"), ("robosuite",), ("openvla",), ("../bad",)]
)
def test_ambiguous_reserved_and_invalid_names_fail_before_loading(monkeypatch, names):
    register(monkeypatch, *(entry(name) for name in names))
    with pytest.raises(ValueError):
        backends.providers()
    with pytest.raises(ValueError):
        backends.make_environment(config(names[0])) if names[
            0
        ] != "robosuite" else integration_catalog()


def test_metadata_cannot_promote_unverified_policy(monkeypatch):
    from robogogogo.workbench.workflows import models

    register(monkeypatch)
    model = {**models.RECIPES[0], "status": "unverified", "validation": "Imported publisher score"}
    monkeypatch.setattr(models, "RECIPES", [model])
    row = next(r for r in integration_catalog()["integrations"] if r["role"] == "policy")
    assert row["level"] == "inspectable"
    assert row["checkpoint"]["revision"] == model["revision"]


def test_native_plugin_check_round_trips_episode_and_preserves_unknown_success(
    tmp_path, monkeypatch
):
    pytest.importorskip("gymnasium")
    from robogogogo.workbench.gym_backend import GymEnvironment

    register(monkeypatch, entry(factory=GymEnvironment))
    output = tmp_path / "check"
    result = adapter_check.check_environment(config("example-pendulum"), output, steps=4)
    assert result["status"] == "passed", result
    assert result["steps"] == 4
    assert result["success_known"] is False
    assert result["repeated_seed_state_equal"] is True
    episode = Episode(output / result["episode"]["path"])
    assert episode.data["state"].shape == (5, 3)
    assert len(result["episode"]["sha256"]) == 64
    original = (output / "report.json").read_bytes()
    with pytest.raises(FileExistsError):
        adapter_check.check_environment(config("example-pendulum"), output)
    assert (output / "report.json").read_bytes() == original


@pytest.mark.parametrize("broken", ["timestamp", "semantics"])
def test_failed_native_adapter_is_closed_and_failure_is_retained(tmp_path, monkeypatch, broken):
    pytest.importorskip("gymnasium")
    from robogogogo.workbench.gym_backend import GymEnvironment

    closed = []

    class Broken(GymEnvironment):
        def step(self, action):
            result = super().step(action)
            if broken == "timestamp":
                return replace(result, observation=replace(result.observation, timestamp=999))
            self.spec = replace(self.spec, action_semantics={"changed": True})
            return result

        def close(self):
            closed.append(True)
            super().close()

    register(monkeypatch, entry(factory=Broken))
    result = adapter_check.check_environment(config("example-pendulum"), tmp_path / "check")
    assert result["status"] == "failed"
    assert closed == [True]
    assert "error" in result
    assert not (tmp_path / "check/episode.zip").exists()
    assert json.loads((tmp_path / "check/report.json").read_text())["status"] == "failed"


def test_cli_list_is_json_and_does_not_run_an_adapter(monkeypatch, capsys):
    register(monkeypatch, entry())
    assert adapter_check.main(["list", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["schema"] == "robogogogo-integrations-v1"


def test_installed_distribution_runs_in_workflow_child_processes(tmp_path, monkeypatch):
    pytest.importorskip("gymnasium")
    example = Path(__file__).resolve().parents[1] / "examples/integrations/pendulum-plugin"
    site = tmp_path / "plugin-site"
    site.mkdir()
    (site / "example_adapter.py").write_bytes((example / "example_adapter.py").read_bytes())
    dist = site / "example_adapter-0.1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Name: example-adapter\nVersion: 0.1.0\n")
    (dist / "entry_points.txt").write_text(
        "[robogogogo.environments]\nexample-pendulum = example_adapter:create_environment\n"
    )
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.setenv("PYTHONPATH", str(site) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    assert backends.providers()["example-pendulum"]["distribution"]["version"] == "0.1.0"
    with JobManagerForTest(tmp_path / "jobs") as manager:
        job = manager.submit(json.loads((example / "workflow.json").read_text()))
        deadline = time.monotonic() + 30
        while job["status"] in {"running", "queued"} and time.monotonic() < deadline:
            time.sleep(0.02)
            job = manager.get(job["id"])
        if job["status"] in {"running", "queued"}:
            manager.cancel(job["id"])
        assert job["status"] == "succeeded", job
        archives = list((manager.root / job["id"]).rglob("task-*-seed-*.zip"))
        assert len(archives) == 1
        episode = Episode(archives[0])
        assert episode.steps == 4
        assert episode.spec.config.backend == "example-pendulum"
        assert not episode.data["success_known"].any()
        assert (episode.data["state"][0] != episode.data["state"][-1]).any()
        receipts = list((manager.root / job["id"]).rglob("environment-plugin.json"))
        assert len(receipts) == 2
        assert all(
            json.loads(p.read_text())["distribution"]["version"] == "0.1.0" for p in receipts
        )
