"""Local installation diagnostics. No model downloads, provider calls or credentials."""

import csv
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile
from importlib import metadata, resources
from pathlib import Path

from .runtime_status import (
    RUNTIMES,
    inspect_runtime,
    probe_imports,
    runtime_inventory,
    runtime_python,
)


def workspace_check(workspace):
    workspace = Path(workspace).expanduser().resolve()
    parent = workspace
    while not parent.exists() and parent != parent.parent:
        parent = parent.parent
    try:
        free = round(shutil.disk_usage(parent).free / 1024**3, 2)
        with tempfile.TemporaryFile(dir=workspace if workspace.is_dir() else parent) as stream:
            stream.write(b"robogogogo workspace check\n")
            stream.flush()
        return dict(
            id="workspace",
            label="Workspace storage",
            status="ok",
            free_gb=free,
            message="Workspace storage accepts writes. Free space describes the filesystem; user quotas may be lower.",
        )
    except OSError as error:
        return dict(
            id="workspace",
            label="Workspace storage",
            status="error",
            error_type=type(error).__name__,
            message="Workspace storage cannot accept writes. Choose a writable --workspace with sufficient quota.",
        )


def bundle_check():
    from ..frontend import REQUIRED_PAGES

    try:
        data = resources.files("robogogogo.workbench.workflows").joinpath("ui.zip").read_bytes()
        import io

        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if archive.testzip() is not None or not set(REQUIRED_PAGES) <= set(archive.namelist()):
                raise ValueError("Missing bundled application pages")
        return dict(
            id="ui",
            label="Bundled application",
            status="ok",
            message="All required application pages are bundled; Node.js is not required.",
        )
    except (OSError, ValueError, zipfile.BadZipFile):
        return dict(
            id="ui",
            label="Bundled application",
            status="error",
            message="The application bundle is incomplete. Reinstall a complete robogogogo release.",
        )


def gpu_inventory():
    executable = shutil.which("nvidia-smi")
    if not executable:
        return dict(available=False, devices=[])
    try:
        result = subprocess.run(
            [
                executable,
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if result.returncode:
            raise ValueError("GPU query failed")
        rows = list(csv.reader(result.stdout[:8192].splitlines()))
        return dict(
            available=bool(rows),
            devices=[
                dict(name=row[0].strip(), memory_total_mb=int(row[1]), memory_free_mb=int(row[2]))
                for row in rows
            ],
        )
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return dict(available=False, devices=[])


def collect_report(workspace, *, checkout=None, runtime=None):
    if runtime is not None and runtime not in RUNTIMES:
        raise ValueError("Choose a registered runtime")
    version = metadata.version("robogogogo")
    imports = probe_imports(
        sys.executable,
        ["numpy", "PIL", "fastapi", "uvicorn", "robogogogo.workbench.workflows.api"],
        timeout=60,
    )
    timed_out = imports.get("error_type") == "Timeout"
    core = dict(
        id="core",
        label="Workbench Python dependencies",
        status="ok" if imports["ok"] else "warning" if timed_out else "error",
        message="Core workbench imports succeeded."
        if imports["ok"]
        else "Core dependency inspection exceeded 60 seconds. Readiness is unconfirmed; the existing environment was left intact. Retry the system check when disk reads have completed."
        if timed_out
        else "A core Python import failed. Reinstall robogogogo in its local environment.",
        imports=imports,
    )
    core_packages = {}
    for name in ("numpy", "pillow", "fastapi", "uvicorn", "uv", "jax"):
        try:
            core_packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            core_packages[name] = None
    if any(version is None for version in core_packages.values()):
        core.update(
            status="error",
            message="A required app package is missing. Reinstall robogogogo in its local environment.",
        )
    checks = [core, bundle_check(), workspace_check(workspace)]
    if sys.platform == "win32":
        checks.append(
            dict(
                id="platform",
                label="Platform",
                status="error",
                message="Use WSL2 for robogogogo on Windows; native Windows job execution is not supported.",
            )
        )
    core_ready = all(row["status"] == "ok" for row in checks)
    # Do not expose executable paths, source URLs, environment variables or log text in shareable JSON.
    runtimes = [
        {key: value for key, value in row.items() if key != "python"}
        for row in runtime_inventory(workspace, checkout)
    ]
    checked = None
    if runtime:
        python, source = runtime_python(workspace, checkout, runtime)
        checked = inspect_runtime(python, runtime, deep=True)
        checked["source"] = source
        if not checked["installed"]:
            checks.append(
                dict(
                    id="selected_runtime",
                    label=f"Runtime: {runtime}",
                    status="error",
                    message=checked["message"],
                )
            )
        else:
            checks.append(
                dict(
                    id="selected_runtime",
                    label=f"Runtime: {runtime}",
                    status="ok",
                    message="Selected runtime imports succeeded; no model or simulator task was started.",
                )
            )
    return dict(
        schema="robogogogo-system-check-v1",
        application_version=version,
        core_packages=core_packages,
        python_version=platform.python_version(),
        platform=sys.platform,
        architecture=platform.machine(),
        ready=all(row["status"] == "ok" for row in checks),
        core_ready=core_ready,
        checks=checks,
        runtimes=runtimes,
        checked_runtime=checked,
        gpu=gpu_inventory(),
        scope="Checks local software and storage. Optional runtimes are installed on demand. Imports do not establish physics rendering or model task performance.",
    )


def run_recorded_self_test(workspace, *, checkout=None, timeout=45):
    from .workflows.graph import templates
    from .workflows.jobs import JobManager

    root = Path(workspace) / "diagnostics" / "self-tests" / uuid.uuid4().hex
    manager = JobManager(root / "jobs", checkout=checkout)
    try:
        graph = next(value["graph"] for value in templates() if value["id"] == "vla-demo")
        graph["name"] = "Installation self-test · recorded workflow"
        job = manager.submit(graph)
        deadline = time.monotonic() + timeout
        while job["status"] in ("queued", "running") and time.monotonic() < deadline:
            time.sleep(0.05)
            job = manager.get(job["id"])
        if job["status"] in ("queued", "running"):
            manager.cancel(job["id"])
        ok = job["status"] == "succeeded"
        return dict(
            ok=ok,
            mode="recorded",
            message="Recorded archive, workflow execution and report generation passed. Fresh physics and model inference were not tested."
            if ok
            else "The recorded workflow self-test failed. Check the installation and workspace storage.",
        )
    finally:
        manager.close()


def run_cli(workspace, *, checkout=None, runtime=None, self_test=False, as_json=False):
    try:
        report = collect_report(workspace, checkout=checkout, runtime=runtime)
        if self_test:
            core_ready = report["core_ready"]
            if core_ready:
                report["self_test"] = run_recorded_self_test(workspace, checkout=checkout)
            else:
                report["self_test"] = dict(
                    ok=False,
                    message="Resolve the failed installation checks before running the self-test.",
                )
            report["ready"] = report["ready"] and report["self_test"]["ok"]
    except (OSError, ValueError, RuntimeError, ImportError, metadata.PackageNotFoundError) as error:
        report = dict(
            schema="robogogogo-system-check-v1",
            ready=False,
            checks=[],
            error_type=type(error).__name__,
            message="The installation check could not finish. Check local package installation and workspace access.",
        )
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        print(f"robogogogo doctor: {'ready' if report['ready'] else 'action needed'}")
        for check in report.get("checks", []):
            print(f"  {check['status'].upper()}: {check['label']} — {check['message']}")
        if report.get("message"):
            print(report["message"])
        if "self_test" in report:
            print(report["self_test"]["message"])
        print(
            "Use --json for a shareable diagnostic report; it excludes environment variables and logs."
        )
    return 0 if report["ready"] else 1
