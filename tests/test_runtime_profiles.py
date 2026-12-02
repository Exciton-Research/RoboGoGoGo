"""Qualified runtime upgrades preserve legacy directories and reject stale dependencies."""

import json
import sys
from importlib import metadata
from types import SimpleNamespace

import pytest

from robogogogo.workbench import runtime_status
from robogogogo.workbench.runtime_status import (
    RUNTIME_PROFILES,
    inspect_runtime,
    runtime_directory,
    runtime_python,
    write_receipt,
)
from robogogogo.workbench.workflows.jobs import JobManager


def interpreter(directory):
    python = directory / "bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    return python


def test_legacy_runtime_is_preserved_and_not_selected_for_a_qualified_replacement(tmp_path):
    checkout, workspace = tmp_path / "checkout", tmp_path / "workspace"
    old = [
        interpreter(workspace / "environments/sb3-panda"),
        interpreter(checkout / "runs/workbench/.venv-sb3-panda"),
    ]
    for python in old:
        (python.parent.parent / "old-experiment.txt").write_text("preserve this setup")
    assert runtime_python(workspace, checkout, "sb3-panda") == (sys.executable, "application")
    replacement = interpreter(checkout / "runs/workbench/.venv-sb3-panda-torch213")
    assert runtime_python(workspace, checkout, "sb3-panda") == (str(replacement), "checkout")
    local = interpreter(runtime_directory(workspace, "sb3-panda"))
    assert runtime_python(workspace, checkout, "sb3-panda") == (str(local), "workspace")
    assert runtime_directory(workspace, "ufactory") == workspace / "environments/ufactory"
    for python in old:
        assert python.is_file()
        assert (python.parent.parent / "old-experiment.txt").read_text() == "preserve this setup"


@pytest.mark.parametrize("torch_version", ["2.7.1", None, "2.13.0", "2.13.0+cpu"])
@pytest.mark.parametrize("receipt", [False, True])
def test_profile_checks_dependencies_even_when_app_and_receipt_versions_match(
    tmp_path, monkeypatch, torch_version, receipt
):
    python = interpreter(runtime_directory(tmp_path, "sb3-panda"))
    packages = {"torch": torch_version, "sb3-contrib": "2.7.0"}
    if receipt:
        write_receipt(
            python.parent.parent,
            dict(
                status="ready",
                app_version=metadata.version("robogogogo"),
                dependency_check="passed",
                imports={"ok": True},
                packages=packages,
            ),
        )
    commands = []

    def probe(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(["2.7.0", metadata.version("robogogogo"), packages]),
        )

    monkeypatch.setattr(runtime_status.subprocess, "run", probe)
    monkeypatch.setattr(runtime_status, "probe_imports", lambda *a, **kw: {"ok": True})
    value = inspect_runtime(python, "sb3-panda")
    supported = torch_version in ("2.13.0", "2.13.0+cpu")
    assert value["installed"] is supported
    if not supported:
        assert value["state"] == "update_needed"
        assert "qualified dependency profile" in value["message"]
    assert "'torch'" in commands[0][-1]


def test_workflow_prepares_replacement_beside_existing_workspace_runtime(tmp_path, monkeypatch):
    legacy = interpreter(tmp_path / "environments/sb3-panda")
    (legacy.parent.parent / "retained.txt").write_text("old runtime")
    manager = JobManager(tmp_path / "jobs")
    checks = iter([False, True])
    commands = []
    monkeypatch.setattr(manager, "_ready", lambda *a, **kw: next(checks))
    monkeypatch.setattr(manager, "python", lambda backend: sys.executable)
    monkeypatch.setattr(
        manager, "_command", lambda identity, node, command, message: commands.append(command)
    )
    try:
        manager._ensure_runtime("qualification", "model", "sb3-panda")
        assert commands[0][-2:] == ["sb3-panda", str(tmp_path / "environments/sb3-panda-torch213")]
        assert (legacy.parent.parent / "retained.txt").read_text() == "old runtime"
    finally:
        manager.close()


def test_declared_installation_matches_the_qualified_runtime_profile():
    import tomllib
    from pathlib import Path

    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())
    required = RUNTIME_PROFILES["sb3-panda"]["requirements"]["torch"]
    assert f"torch=={required}" in project["project"]["optional-dependencies"]["sb3-panda"]


def reference_qualification():
    return {
        "recipe": "sb3-panda-push",
        "seeds": [0, 1],
        "model_identity": {
            "config_sha256": "binding",
            "source_checkpoint_sha256": "source",
            "converted_actor_sha256": "actor",
        },
        "rows": [
            {"seed": 0, "target": [0.0, 0.1, 0.02], "success": True, "steps": 9},
            {"seed": 1, "target": [0.1, 0.0, 0.02], "success": False, "steps": 50},
        ],
    }


def compare_qualification(candidate, reference):
    import runpy
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts/check-panda-policies.py"
    return runpy.run_path(str(script))["compare_qualification"](candidate, reference)


@pytest.mark.parametrize("change", ["outcomes", "goal", "weights", "missing", "duplicate"])
def test_qualification_rejects_changed_conditions_even_with_the_same_aggregate_score(change):
    import copy

    reference = reference_qualification()
    candidate = copy.deepcopy(reference)
    if change == "outcomes":
        candidate["rows"][0]["success"], candidate["rows"][1]["success"] = False, True
    elif change == "goal":
        candidate["rows"][0]["target"][0] = 0.5
    elif change == "weights":
        candidate["model_identity"]["source_checkpoint_sha256"] = "other checkpoint"
    elif change == "missing":
        candidate["rows"].pop()
    else:
        candidate["rows"].append(candidate["rows"][0])
    assert compare_qualification(candidate, reference)["status"] == "failed"


def test_qualification_accepts_exact_conditions_and_an_explicit_seed_subset():
    import copy

    reference = reference_qualification()
    assert compare_qualification(reference, reference)["status"] == "passed"
    subset = copy.deepcopy(reference)
    subset["seeds"], subset["rows"] = [0], subset["rows"][:1]
    assert compare_qualification(subset, reference)["status"] == "passed"


@pytest.mark.parametrize("name", ["sb3-panda", ".venv-sb3-panda", "custom-old-runtime"])
def test_old_server_setup_cannot_overwrite_a_preserved_runtime(tmp_path, monkeypatch, name):
    from robogogogo.workbench.workflows import environment

    directory = tmp_path / name
    python = interpreter(directory)
    write_receipt(
        directory,
        dict(
            status="ready",
            app_version=metadata.version("robogogogo"),
            dependency_check="passed",
            imports={"ok": True},
            packages={"torch": "2.7.1+cpu"},
        ),
    )
    receipt = (directory / runtime_status.RECEIPT).read_bytes()
    monkeypatch.setattr(environment, "_install", lambda *a: pytest.fail("Keep old environment"))
    with pytest.raises(RuntimeError, match="previous environment was left intact"):
        environment.install("sb3-panda", directory)
    assert python.exists()
    assert (directory / runtime_status.RECEIPT).read_bytes() == receipt
    assert not list(tmp_path.glob("*.setup.lock"))


def test_catalog_requires_restart_when_runtime_source_changes(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from robogogogo.workbench.workflows.api import create_app

    source = tmp_path / "runtime_status.py"
    source.write_text("previous runtime profile")
    monkeypatch.setattr(runtime_status, "__file__", str(source))
    with TestClient(create_app(workspace=tmp_path / "workspace/jobs")) as client:
        response = client.get("/api/workbench/catalog")
        assert response.status_code == 200
        assert response.json()["runtime_profiles"] == RUNTIME_PROFILES
        source.write_text("updated runtime profile")
        response = client.get("/api/workbench/catalog")
        assert response.status_code == 503
        assert "restart" in response.json()["detail"].lower()
        assert client.get("/api/workbench/jobs").json() == []
