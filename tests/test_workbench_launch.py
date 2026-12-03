"""Launching again should open the existing app without touching its jobs."""

import json
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from robogogogo.workbench.runtime_status import RUNTIME_PROFILES
from robogogogo.workbench.workflows import __main__ as launcher


@pytest.fixture
def listener(tmp_path):
    workspace = tmp_path / "workspace"
    config = {
        "product": "robogogogo",
        "workspace": str(workspace),
        "formats": True,
        "catalog_status": 200,
        "catalog_delay": 0,
        "runtime_profiles": RUNTIME_PROFILES,
    }
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            value = (
                {"product": config["product"], "service": "workbench"}
                if self.path == "/api/app"
                else {"workspace_root": config["workspace"]}
                if self.path == "/api/workbench/formats"
                else {
                    "workspace": config["workspace"],
                    "runtime_profiles": config["runtime_profiles"],
                }
            )
            if self.path == "/api/workbench/formats" and not config["formats"]:
                self.send_error(404)
                return
            if self.path == "/api/workbench/catalog" and config["catalog_status"] != 200:
                self.send_error(config["catalog_status"])
                return
            if self.path == "/api/workbench/catalog":
                time.sleep(config["catalog_delay"])
            raw = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_port, workspace, config, requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


@pytest.mark.parametrize("no_browser", [False, True])
def test_launch_reuses_matching_workspace_without_setup(listener, monkeypatch, capsys, no_browser):
    port, workspace, _, requests = listener
    opened = []
    monkeypatch.setattr(launcher, "open_browser_url", lambda url: opened.append(url))
    monkeypatch.setattr(
        launcher, "static_directory", lambda *a: pytest.fail("Existing app must not extract assets")
    )
    arguments = ["--port", str(port), "--workspace", str(workspace)]
    if no_browser:
        arguments.append("--no-browser")
    assert launcher.main(arguments) == 0
    assert not workspace.exists()  # No new directories, environment or workspace lock.
    assert requests == ["/api/app", "/api/workbench/formats", "/api/workbench/catalog"]
    assert opened == ([] if no_browser else [f"http://127.0.0.1:{port}/workbench/"])
    assert "already running" in capsys.readouterr().out


def test_older_workbench_uses_catalog_identity(listener, monkeypatch):
    port, workspace, config, requests = listener
    config["formats"] = False
    monkeypatch.setattr(launcher, "static_directory", lambda *a: pytest.fail("No asset setup"))
    assert launcher.main(["--port", str(port), "--workspace", str(workspace), "--no-browser"]) == 0
    assert requests[-1] == "/api/workbench/catalog"


@pytest.mark.parametrize("other_service", [False, True])
def test_launch_does_not_open_other_services_or_workspaces(
    listener, monkeypatch, capsys, other_service
):
    port, workspace, config, requests = listener
    if other_service:
        config["product"] = "another-app"
    else:
        config["workspace"] = str(workspace / "another-workspace")
    monkeypatch.setattr(
        launcher, "open_browser_url", lambda *a: pytest.fail("Do not open wrong app")
    )
    monkeypatch.setattr(
        launcher, "static_directory", lambda *a: pytest.fail("Do not change assets")
    )
    assert launcher.main(["--port", str(port), "--workspace", str(workspace)]) == 2
    assert not workspace.exists()
    assert "usage:" not in capsys.readouterr().err
    if other_service:
        assert requests == ["/api/app"]


def test_free_port_starts_new_workbench(tmp_path, monkeypatch):
    import uvicorn

    from robogogogo.workbench.workflows import api

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    workspace = tmp_path / "fresh"
    app = object()
    calls = []
    monkeypatch.setattr(launcher, "static_directory", lambda root: tmp_path)
    monkeypatch.setattr(api, "create_app", lambda **kwargs: app)
    monkeypatch.setattr(
        uvicorn, "run", lambda application, **kwargs: calls.append((application, kwargs))
    )
    assert launcher.main(["--port", str(port), "--workspace", str(workspace), "--no-browser"]) == 0
    assert workspace.is_dir()
    assert calls == [(app, {"host": "127.0.0.1", "port": port, "access_log": False})]


@pytest.mark.parametrize("outcome", [0, 1, "timeout"])
def test_browser_helper_failure_is_quiet_and_bounded(monkeypatch, capsys, outcome):
    def browser(command, **kwargs):
        assert command[-1] == "http://127.0.0.1:8765/workbench/"
        assert kwargs["stdin"] == kwargs["stdout"] == kwargs["stderr"] == subprocess.DEVNULL
        assert kwargs["timeout"] == 5
        if outcome == "timeout":
            raise subprocess.TimeoutExpired(command, 5)
        return SimpleNamespace(returncode=outcome)

    monkeypatch.setattr(launcher.subprocess, "run", browser)
    launcher.open_browser_url("http://127.0.0.1:8765/workbench/")
    output = capsys.readouterr()
    assert not output.err
    assert bool(output.out) == (outcome != 0)


@pytest.mark.parametrize("status", [500, 503])
def test_matching_but_broken_workbench_is_not_reported_as_ready(
    listener, monkeypatch, capsys, status
):
    port, workspace, config, requests = listener
    config["catalog_status"] = status
    monkeypatch.setattr(
        launcher, "open_browser_url", lambda *a: pytest.fail("Do not open a broken app")
    )
    monkeypatch.setattr(
        launcher, "static_directory", lambda *a: pytest.fail("Do not touch the workspace")
    )
    assert launcher.main(["--port", str(port), "--workspace", str(workspace)]) == 2
    assert not workspace.exists()
    output = capsys.readouterr()
    assert "already running" not in output.out
    assert "cannot load its catalog" in output.err
    assert f"HTTP {status}" in output.err
    assert "Ctrl+C" in output.err
    assert requests[-1] == "/api/workbench/catalog"


@pytest.mark.parametrize("profiles", [None, {}, {"sb3-panda": {"revision": "previous"}}])
def test_launcher_rejects_a_stale_runtime_profile_without_touching_the_workspace(
    listener, monkeypatch, capsys, profiles
):
    port, workspace, config, _ = listener
    config["runtime_profiles"] = profiles
    monkeypatch.setattr(launcher, "open_browser_url", lambda *a: pytest.fail("Stale runtime"))
    monkeypatch.setattr(launcher, "static_directory", lambda *a: pytest.fail("No writes"))
    assert launcher.main(["--port", str(port), "--workspace", str(workspace)]) == 2
    assert not workspace.exists()
    output = capsys.readouterr()
    assert "another runtime configuration" in output.err
    assert "already running" not in output.out


def test_slow_healthy_catalog_is_reused_without_interrupting_server(listener, monkeypatch, capsys):
    port, workspace, config, _ = listener
    config["catalog_delay"] = 2.2
    monkeypatch.setattr(launcher, "static_directory", lambda *a: pytest.fail("No asset setup"))
    assert launcher.main(["--port", str(port), "--workspace", str(workspace), "--no-browser"]) == 0
    assert "already running" in capsys.readouterr().out
    assert not workspace.exists()


def test_catalog_timeout_does_not_advise_killing_running_jobs(listener, monkeypatch, capsys):
    port, workspace, _, _ = listener
    original = launcher.local_json

    def probe(port, path):
        if path == "/api/workbench/catalog":
            raise TimeoutError("busy")
        return original(port, path)

    monkeypatch.setattr(launcher, "local_json", probe)
    assert launcher.main(["--port", str(port), "--workspace", str(workspace), "--no-browser"]) == 2
    output = capsys.readouterr()
    assert "did not respond within 30 seconds" in output.err
    assert "Ctrl+C" not in output.err
    assert not workspace.exists()
