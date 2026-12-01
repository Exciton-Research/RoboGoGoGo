"""Managed setup must survive ambient cache settings and expose genuine failures."""

import json
import sys
import time
from types import SimpleNamespace

import pytest

from robogogogo.workbench.workflows.graph import templates
from robogogogo.workbench.workflows.jobs import JobManager
from robogogogo.workbench.workflows.model_progress import checkpoint_progress


@pytest.mark.parametrize("local_sdk", [False, True])
def test_installer_uses_workspace_caches_despite_inherited_temporary_cache(
    tmp_path, monkeypatch, local_sdk
):
    from robogogogo.workbench.workflows import environment

    root = tmp_path / "workspace"
    directory = root / "environments/libero"
    (directory / "bin").mkdir(parents=True)
    (directory / "bin/python").touch()
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "unusable-cache"))
    monkeypatch.setenv("UV_PYTHON_INSTALL_DIR", str(tmp_path / "unusable-python"))
    monkeypatch.setenv("UV_HTTP_TIMEOUT", "300")
    if local_sdk:
        checkout = tmp_path / "source-checkout"
        sdk = checkout / "packages/robogogogo-sdk"
        sdk.mkdir(parents=True)
        (sdk / "pyproject.toml").write_text("# Synthetic local SDK fixture\n")
        monkeypatch.setenv("ROBOGOGOGO_PACKAGE_SOURCE", checkout.as_uri())
    else:
        monkeypatch.delenv("ROBOGOGOGO_PACKAGE_SOURCE", raising=False)
    calls = []
    monkeypatch.setattr(
        environment.subprocess,
        "run",
        lambda command, **kwargs: (
            calls.append(command)
            or SimpleNamespace(
                returncode=0, stdout=json.dumps({"python_version": "3.12", "packages": {}})
            )
        ),
    )
    probes = []
    monkeypatch.setattr(
        environment,
        "probe_imports",
        lambda *a, **kw: probes.append(kw) or {"ok": True, "checked": []},
    )
    monkeypatch.setattr(environment, "package_requirement", lambda backend: "robogogogo[libero]")
    environment.install("libero", directory)
    assert environment.os.environ["UV_CACHE_DIR"] == str(root / "uv-cache")
    assert environment.os.environ["UV_PYTHON_INSTALL_DIR"] == str(root / "python")
    assert any("robogogogo[libero]" in command for command in calls)
    if local_sdk:
        assert any("--overrides" in command for command in calls)
        assert sdk.as_uri() in (root / "local-sdk-override.txt").read_text()
    assert any(command[1:3] == ["pip", "check"] for command in calls)
    assert probes == [{"timeout": 300, "details": True}]


def test_child_caches_are_private_and_storage_errors_are_actionable(tmp_path, monkeypatch):
    from test_visual_workflows import wait

    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "unusable-cache"))
    monkeypatch.setenv("UV_PYTHON_INSTALL_DIR", str(tmp_path / "unusable-python"))
    manager = JobManager(tmp_path / "jobs")
    program = """import json,os,sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({k:os.environ[k] for k in ['UV_CACHE_DIR','UV_PYTHON_INSTALL_DIR','TMPDIR']}))
print('Disk quota exceeded',flush=True)
sys.exit(1)
"""

    def execute(identity, node, inputs, folder):
        manager._command(
            identity,
            node["id"],
            [sys.executable, "-c", program, str(folder / "environment.json")],
            "Preparing local runtime",
        )

    monkeypatch.setattr(manager, "_execute", execute)
    try:
        job = wait(manager, manager.submit(templates()[0]["graph"])["id"])
        assert job["status"] == "failed"
        node = job["nodes"]["sample"]
        assert "Local storage quota" in node["message"] and "--workspace" in node["message"]
        assert job["error"] == "sample: " + node["message"]
        env = json.loads((manager.root / job["id"] / "sample/environment.json").read_text())
        assert env == {
            "UV_CACHE_DIR": str(tmp_path / "uv-cache"),
            "UV_PYTHON_INSTALL_DIR": str(tmp_path / "python"),
            "TMPDIR": str(manager.root / "tmp"),
        }
    finally:
        manager.close()


def test_checkpoint_progress_tracks_partial_files_and_never_announces_failed_download_ready(
    tmp_path,
):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    partial = checkpoint / "weights.incomplete"
    partial.write_bytes(b"x" * 5000)
    (checkpoint / "config.json").write_bytes(b"x" * 1000)
    output = tmp_path / "progress.json"
    with checkpoint_progress(checkpoint, output, approximate_bytes=10000, interval=0.01):
        assert json.loads(output.read_text())["bytes_on_disk"] == 5000
        partial.write_bytes(b"x" * 10000)
        for _ in range(100):
            if json.loads(output.read_text())["bytes_on_disk"] == 10000:
                break
            time.sleep(0.01)
        assert json.loads(output.read_text())["bytes_on_disk"] == 10000
        partial.rename(checkpoint / "model.safetensors")
    assert json.loads(output.read_text())["phase"] == "model_ready"
    with pytest.raises(RuntimeError):
        with checkpoint_progress(checkpoint, output):
            raise RuntimeError("network failure")
    assert json.loads(output.read_text())["phase"] == "preparing_model"


def test_every_template_declares_behavior_and_requirements():
    values = templates()
    assert {v["category"] for v in values} == {"basics", "models", "experimental"}
    assert all(v["requirements"] and v["behavior"] for v in values)
    transfer = next(v for v in values if v["id"] == "smolvla-transfer")
    assert transfer["category"] == "experimental" and "did not solve" in transfer["behavior"]


def test_model_worker_publishes_checkpoint_progress_to_node(tmp_path, monkeypatch):
    import robogogogo.workbench.workflows.jobs as jobs

    monkeypatch.setattr(jobs, "COMMAND_POLL_SECONDS", 0.02)
    manager = JobManager(tmp_path / "jobs")
    identity = "a" * 32
    manager.jobs[identity] = {
        "id": identity,
        "status": "succeeded",  # This unit invokes the worker directly, outside the executor.
        "graph": {"nodes": [{"id": "model", "type": "model"}]},
        "nodes": {"model": {"status": "running"}},
    }
    manager._save(manager.jobs[identity])
    output = manager.root / identity / "model/model.progress.json"
    output.parent.mkdir()
    program = """import json,sys,time
from pathlib import Path
p=Path(sys.argv[1])
p.write_text(json.dumps({'phase':'preparing_model','bytes_on_disk':5000,'approximate_bytes':10000}))
time.sleep(.15)
p.write_text(json.dumps({'phase':'model_ready','bytes_on_disk':10000,'approximate_bytes':10000}))
"""
    try:
        manager._command(
            identity, "model", [sys.executable, "-c", program, str(output)], "Preparing model"
        )
        progress = manager.get(identity)["nodes"]["model"]["progress"]
        assert progress["phase"] == "model_ready"
        assert progress["bytes_on_disk"] == progress["approximate_bytes"] == 10000
    finally:
        manager.close()


def test_scene_failure_exposes_the_underlying_cause_without_hiding_the_log(tmp_path):
    manager = JobManager(tmp_path / "jobs")
    identity = "c" * 32
    manager.jobs[identity] = {
        "id": identity,
        "status": "succeeded",
        "graph": {"nodes": [{"id": "task", "type": "task"}]},
        "nodes": {"task": {"status": "running"}},
    }
    manager._save(manager.jobs[identity])
    try:
        with pytest.raises(RuntimeError, match="Missing LIBERO assets at /expected/assets"):
            manager._command(
                identity,
                "task",
                [
                    sys.executable,
                    "-c",
                    "raise FileNotFoundError('Missing LIBERO assets at /expected/assets')",
                ],
                "Creating Panda",
            )
        assert "Traceback" in (manager.root / identity / "run.log").read_text()
    finally:
        manager.close()
