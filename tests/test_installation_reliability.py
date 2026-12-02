"""Interrupted setup, diagnostics, and offline verification are user-facing contracts."""

import json
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from robogogogo.workbench import doctor, runtime_status
from robogogogo.workbench.runtime_status import (
    RECEIPT,
    inspect_runtime,
    read_receipt,
    write_receipt,
)
from robogogogo.workbench.workflows.api import create_app
from robogogogo.workbench.workflows.jobs import JobManager


def interpreter(tmp_path):
    python = tmp_path / "environments/ufactory/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    return python


def ready_receipt():
    return dict(
        status="ready",
        app_version=metadata.version("robogogogo"),
        dependency_check="passed",
        imports={"ok": True, "checked": ["gymnasium"]},
        packages={"panda-gym": "3.0.7"},
    )


def metadata_response(packages=None):
    return SimpleNamespace(
        returncode=0,
        stdout=json.dumps(
            ["3.0.7", metadata.version("robogogogo"), packages or {"panda-gym": "3.0.7"}]
        ),
    )


@pytest.mark.parametrize("status", ["installing", "failed", "invalid"])
def test_incomplete_setup_cannot_pass_readiness_even_with_matching_versions(
    tmp_path, monkeypatch, status
):
    python = interpreter(tmp_path)
    write_receipt(python.parent.parent, {"status": status})
    monkeypatch.setattr(
        runtime_status.subprocess,
        "run",
        lambda *a, **kw: pytest.fail("Do not trust package metadata for incomplete setup"),
    )
    assert inspect_runtime(python, "ufactory")["state"] == "incomplete"
    assert not inspect_runtime(python, "ufactory")["installed"]


def test_bad_ready_receipt_is_not_treated_as_verified_setup(tmp_path):
    python = interpreter(tmp_path)
    (python.parent.parent / RECEIPT).write_text(
        json.dumps({"schema": "robogogogo-runtime-v1", "status": "ready"})
    )
    assert read_receipt(python)["status"] == "invalid"


def test_manual_diffusion_metadata_cannot_hide_an_empty_upstream_wheel(tmp_path, monkeypatch):
    python = interpreter(tmp_path)
    monkeypatch.setattr(
        runtime_status.subprocess,
        "run",
        lambda *a, **kw: metadata_response({"diffusion-policy": "0.0.0"}),
    )
    monkeypatch.setattr(
        runtime_status,
        "probe_imports",
        lambda *a, **kw: {
            "ok": False,
            "module": "diffusion_policy",
            "error_type": "ModuleNotFoundError",
        },
    )
    result = inspect_runtime(python, "diffusion-toolhang")
    assert result["state"] == "broken"
    assert result["installed"] is False


def test_dependency_changes_are_detected_without_rejecting_new_policy_packages(
    tmp_path, monkeypatch
):
    python = interpreter(tmp_path)
    write_receipt(python.parent.parent, ready_receipt())
    monkeypatch.setattr(
        runtime_status.subprocess,
        "run",
        lambda *a, **kw: metadata_response({"panda-gym": "3.0.7", "my-policy": "1"}),
    )
    assert inspect_runtime(python, "ufactory")["installed"]
    monkeypatch.setattr(
        runtime_status.subprocess, "run", lambda *a, **kw: metadata_response({"panda-gym": "3.1.0"})
    )
    assert inspect_runtime(python, "ufactory")["state"] == "changed"


def test_setup_history_preserves_previous_verified_package_versions(tmp_path):
    python = interpreter(tmp_path)
    root = python.parent.parent
    write_receipt(root, ready_receipt())
    write_receipt(root, {"status": "installing"})
    histories = list((root / "robogogogo-runtime-history").glob("*.json"))
    assert len(histories) == 1 and json.loads(histories[0].read_text())["packages"] == {
        "panda-gym": "3.0.7"
    }
    assert read_receipt(python)["status"] == "installing"


def test_import_probe_distinguishes_abi_failures_and_ignores_dependency_stdout(monkeypatch):
    monkeypatch.setattr(
        runtime_status.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(
            returncode=0,
            stdout="dependency banner\n"
            + json.dumps(
                {
                    "ok": False,
                    "checked": [],
                    "module": "torch",
                    "error_type": "ImportError",
                    "error_detail": "PRIVATE_LOCAL_IMPORT_DETAIL",
                }
            ),
        ),
    )
    assert runtime_status.probe_imports(sys.executable, ["torch"])["error_type"] == "ImportError"
    assert "PRIVATE_LOCAL_IMPORT_DETAIL" not in json.dumps(
        runtime_status.probe_imports(sys.executable, ["torch"])
    )
    assert (
        runtime_status.probe_imports(sys.executable, ["torch"], details=True)["error_detail"]
        == "PRIVATE_LOCAL_IMPORT_DETAIL"
    )

    def timeout(*a, **kw):
        raise subprocess.TimeoutExpired("probe", 30)

    monkeypatch.setattr(runtime_status.subprocess, "run", timeout)
    assert runtime_status.probe_imports(sys.executable, ["torch"])["error_type"] == "Timeout"


def test_import_timeout_preserves_completed_and_stalled_modules(monkeypatch):
    import robogogogo.workbench.runtime_status as runtime_status

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(
            "probe",
            kwargs["timeout"],
            output=b'dependency banner\n{"checked":["torch"],"module":"torchvision"}\n',
        )

    monkeypatch.setattr(runtime_status.subprocess, "run", timeout)
    result = runtime_status.probe_imports(
        sys.executable, ["torch", "torchvision"], timeout=300, details=True
    )
    assert result["checked"] == ["torch"]
    assert result["module"] == "torchvision"
    assert result["error_type"] == "Timeout"
    assert "300 seconds" in result["error_detail"]
    assert "error_detail" not in runtime_status.probe_imports(sys.executable, ["torch"])


def test_failed_dependency_check_stays_unready_and_cached_retry_repairs_it(tmp_path, monkeypatch):
    from robogogogo.workbench.workflows import environment

    python = interpreter(tmp_path)
    directory = python.parent.parent
    calls = []
    fail = True

    def run(command, **kwargs):
        calls.append(command)
        if command[1:3] == ["pip", "check"] and fail:
            raise subprocess.CalledProcessError(1, command)
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"python_version": "3.11.18", "packages": {"panda-gym": "3.0.7"}}),
        )

    monkeypatch.setattr(environment.subprocess, "run", run)
    monkeypatch.setattr(
        environment, "probe_imports", lambda *a, **kw: {"ok": True, "checked": ["gymnasium"]}
    )
    monkeypatch.setattr(environment, "package_requirement", lambda _: "robogogogo[ufactory]")
    with pytest.raises(subprocess.CalledProcessError):
        environment.install("ufactory", directory)
    assert read_receipt(python)["status"] == "failed"
    fail = False
    environment.install("ufactory", directory)
    assert read_receipt(python)["status"] == "ready"
    assert not any(command[1] == "venv" for command in calls)


def test_unwritable_workspace_is_reported_without_exposing_raw_error(tmp_path, monkeypatch):
    def failure(*args, **kwargs):
        raise OSError("Disk quota exceeded; PRIVATE_VALUE")

    monkeypatch.setattr(doctor.tempfile, "TemporaryFile", failure)
    report = doctor.workspace_check(tmp_path)
    assert report["status"] == "error" and "PRIVATE_VALUE" not in json.dumps(report)


def test_doctor_can_run_while_workspace_is_leased_and_excludes_credentials(tmp_path, monkeypatch):
    jobs = JobManager(tmp_path / "jobs")
    monkeypatch.setattr(doctor, "probe_imports", lambda *a, **kw: {"ok": True, "checked": []})
    try:
        monkeypatch.setenv("HF_TOKEN", "PRIVATE_HF_VALUE")
        monkeypatch.setenv("OPENAI_API_KEY", "PRIVATE_OPENAI_VALUE")
        monkeypatch.setattr(doctor, "runtime_inventory", lambda *a: [])
        report = doctor.collect_report(tmp_path)
        assert report["ready"]
        assert "PRIVATE_" not in json.dumps(report)
        assert str(Path.home()) not in json.dumps(report)
    finally:
        jobs.close()


def test_offline_self_test_never_installs_runtimes_or_downloads_models(tmp_path, monkeypatch):
    monkeypatch.setattr(
        JobManager,
        "_ensure_runtime",
        lambda *a: pytest.fail("Recorded self-test must stay offline"),
    )
    result = doctor.run_recorded_self_test(tmp_path)
    assert result["ok"] and "Fresh physics and model inference were not tested" in result["message"]


def test_system_check_and_self_test_api_are_usable_during_normal_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(doctor, "runtime_inventory", lambda *a: [])
    monkeypatch.setattr(doctor, "probe_imports", lambda *a, **kw: {"ok": True, "checked": []})
    with TestClient(create_app(workspace=tmp_path / "jobs")) as client:
        assert client.get("/api/workbench/system-check").json()["ready"]
        assert client.get("/api/workbench/system-check?runtime=invalid").status_code == 422
        response = client.post("/api/workbench/self-test", json={})
        assert response.status_code == 202
        from test_visual_workflows import wait

        job = wait(client.app.state.jobs, response.json()["id"])
        assert job["status"] == "succeeded" and any(n["artifacts"] for n in job["nodes"].values())


def test_generic_import_names_unsupported_architecture_before_runtime_setup(tmp_path):
    from test_policy_data_loop import checkpoint

    from robogogogo.workbench.workflows.policy_imports import inspect_checkpoint

    value = checkpoint(tmp_path)
    (tmp_path / "checkpoint/config.json").write_text(json.dumps({"type": "diffusion"}))
    with pytest.raises(ValueError, match="currently supports ACT"):
        inspect_checkpoint(value)


def test_failed_preparation_does_not_invalidate_an_untouched_ready_runtime(tmp_path, monkeypatch):
    from robogogogo.workbench.workflows import environment

    python = interpreter(tmp_path)
    directory = python.parent.parent
    write_receipt(directory, ready_receipt())
    monkeypatch.setattr(environment.sys, "executable", str(tmp_path / "unavailable/python"))
    monkeypatch.setattr(environment.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="managed environment installer"):
        environment.install("ufactory", directory)
    assert read_receipt(python)["status"] == "ready"


def test_terminated_installer_leaves_unready_marker_after_restart(tmp_path):
    import time

    python = interpreter(tmp_path)
    directory = python.parent.parent
    stage = tmp_path / "setup-started"
    program = """import sys,time
from pathlib import Path
from robogogogo.workbench.workflows import environment
root=Path(sys.argv[1]); stage=Path(sys.argv[2])
def run(*args,**kwargs):
 stage.write_text('installing')
 time.sleep(60)
environment.subprocess.run=run
environment.install('ufactory',root)
"""
    process = subprocess.Popen([sys.executable, "-c", program, str(directory), str(stage)])
    try:
        deadline = time.monotonic() + 60
        while not stage.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert stage.exists()
        process.terminate()
        process.wait(timeout=3)
        assert read_receipt(python)["status"] == "installing"
        restarted = JobManager(tmp_path / "jobs")
        try:
            assert not restarted._ready("ufactory")
        finally:
            restarted.close()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def test_metadata_timeout_does_not_reinstall_an_existing_runtime(tmp_path, monkeypatch):
    python = interpreter(tmp_path)

    def timed_out(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr(runtime_status.subprocess, "run", timed_out)
    assert inspect_runtime(python, "ufactory")["state"] == "probe_timeout"
    manager = JobManager(tmp_path / "jobs")
    monkeypatch.setattr(manager, "python", lambda backend: str(python))
    commands = []

    def worker(identity, node, command, message):
        assert "robogogogo.workbench.workflows.runtime_check" in command
        commands.append(command)
        output = Path(command[command.index("--output") + 1])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "state": "probe_timeout",
                    "installed": False,
                    "message": "Runtime inspection for ufactory exceeded 120 seconds.",
                }
            )
        )

    monkeypatch.setattr(manager, "_command", worker)
    try:
        with pytest.raises(RuntimeError, match="inspection.*exceeded 120 seconds"):
            manager._ensure_runtime("unused-job", "task", "ufactory")
        assert len(commands) == 1
        assert python.exists()
        assert not (python.parent.parent / RECEIPT).exists()
    finally:
        manager.close()


def test_startup_preserves_finished_history_and_only_persists_interrupted_runs(tmp_path):
    import os

    root = tmp_path / "jobs"
    done = "a" * 32
    pending = "b" * 32
    for identity, status in ((done, "succeeded"), (pending, "running")):
        folder = root / identity
        folder.mkdir(parents=True)
        (folder / "job.json").write_text(
            json.dumps(
                {
                    "id": identity,
                    "status": status,
                    "created_at": 1,
                    "nodes": {"task": {"status": status}},
                    "name": "Preserved user run",
                }
            )
        )
    completed = root / done / "job.json"
    original = completed.read_bytes()
    os.utime(completed, ns=(1, 1))
    manager = JobManager(root)
    try:
        assert manager.get(done)["status"] == "succeeded"
        assert completed.read_bytes() == original
        assert completed.stat().st_mtime_ns == 1
        interrupted = json.loads((root / pending / "job.json").read_text())
        assert interrupted["status"] == interrupted["nodes"]["task"]["status"] == "interrupted"
        assert interrupted["name"] == "Preserved user run"
    finally:
        manager.close()


def test_workflow_probe_uses_longer_budget_and_preserves_dependency_checks(tmp_path, monkeypatch):
    from robogogogo.workbench.workflows import runtime_check

    python = interpreter(tmp_path)
    write_receipt(python.parent.parent, ready_receipt())
    budgets = []

    def metadata_probe(command, **kwargs):
        budgets.append(kwargs["timeout"])
        return metadata_response({"panda-gym": "3.1.0"})

    monkeypatch.setattr(runtime_status.subprocess, "run", metadata_probe)
    assert inspect_runtime(python, "ufactory")["state"] == "changed"
    output = tmp_path / "inspection.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "runtime_check",
            "--python",
            str(python),
            "--runtime",
            "ufactory",
            "--output",
            str(output),
        ],
    )
    runtime_check.main()
    assert budgets == [8, 120]
    assert json.loads(output.read_text())["state"] == "changed"
    assert read_receipt(python)["packages"] == {"panda-gym": "3.0.7"}


def test_verified_workflow_worker_reuses_the_environment_without_installation(
    tmp_path, monkeypatch
):
    python = interpreter(tmp_path)
    write_receipt(python.parent.parent, ready_receipt())
    manager = JobManager(tmp_path / "jobs")
    monkeypatch.setattr(manager, "python", lambda _: str(python))
    calls = []

    def worker(identity, node, command, message):
        assert "robogogogo.workbench.workflows.runtime_check" in command
        calls.append(command)
        path = Path(command[command.index("--output") + 1])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"state": "ready", "installed": True}))

    monkeypatch.setattr(manager, "_command", worker)
    monkeypatch.setattr(manager, "_artifact", lambda *args: None)
    try:
        manager._ensure_runtime("verified-job", "task", "ufactory")
        assert len(calls) == 1
        assert (manager.root / "verified-job/task/runtime-ufactory.json").is_file()
    finally:
        manager.close()


def test_runtime_inspection_worker_can_be_cancelled(tmp_path, monkeypatch):
    import time

    from test_visual_workflows import wait

    from robogogogo.workbench.workflows.graph import templates

    python = tmp_path / "slow-python"
    # Deliberately slow metadata, with no simulator or installer involved.
    python.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(60)\n")
    python.chmod(0o700)
    manager = JobManager(tmp_path / "jobs")
    monkeypatch.setattr(manager, "python", lambda _: str(python))
    monkeypatch.setattr(
        manager,
        "_execute",
        lambda identity, node, inputs, folder: manager._ensure_runtime(
            identity, node["id"], "ufactory"
        ),
    )
    try:
        identity = manager.submit(templates()[0]["graph"])["id"]
        deadline = time.monotonic() + 10
        while identity not in manager.processes and time.monotonic() < deadline:
            time.sleep(0.02)
        assert identity in manager.processes
        manager.cancel(identity)
        assert wait(manager, identity)["status"] == "cancelled"
        assert python.is_file()
        assert not (tmp_path / RECEIPT).exists()
    finally:
        manager.close()


def test_slow_core_inspection_is_unconfirmed_and_never_recommends_reinstallation(
    tmp_path, monkeypatch
):
    budgets = []

    def slow(*args, **kwargs):
        budgets.append(kwargs["timeout"])
        return {"ok": False, "checked": ["numpy"], "module": "PIL", "error_type": "Timeout"}

    monkeypatch.setattr(doctor, "probe_imports", slow)
    monkeypatch.setattr(doctor, "runtime_inventory", lambda *a: [])
    monkeypatch.setattr(doctor, "gpu_inventory", lambda: {"available": False, "devices": []})
    report = doctor.collect_report(tmp_path)
    assert budgets == [60]
    assert not report["ready"]
    core = next(row for row in report["checks"] if row["id"] == "core")
    assert core["status"] == "warning"
    assert "unconfirmed" in core["message"]
    assert "Reinstall" not in core["message"]
    assert core["imports"]["error_type"] == "Timeout"
