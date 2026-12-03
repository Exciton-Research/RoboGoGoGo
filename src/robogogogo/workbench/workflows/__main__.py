"""Launch the local visual robotics workflow editor."""

import argparse
import errno
import http.client
import json
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from ...frontend import static_directory


def local_json(port, path):
    # Probe the local listener only: do not follow redirects to other services.
    timeout = 30 if path == "/api/workbench/catalog" else 5
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request("GET", path, headers={"Accept": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"Local app returned HTTP {response.status} for {path}")
        raw = response.read(1_048_577)
        if len(raw) > 1_048_576:
            raise ValueError("Local app metadata is too large")
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("Invalid local app metadata")
        return value
    finally:
        connection.close()


def running_workspace(port):
    try:
        identity = local_json(port, "/api/app")
        if identity.get("product") != "robogogogo" or identity.get("service") != "workbench":
            return None
        try:
            folder = local_json(port, "/api/workbench/formats")["workspace_root"]
        except (OSError, ValueError, KeyError, http.client.HTTPException):
            # Older workbenches expose their workspace in the catalog.
            folder = local_json(port, "/api/workbench/catalog")["workspace"]
        if not isinstance(folder, str) or not Path(folder).is_absolute():
            return None
        return Path(folder).resolve()
    except (OSError, ValueError, KeyError, http.client.HTTPException):
        return None


def open_browser_url(url):
    # Browser helpers (including remote editors) are best effort. Keep their
    # errors out of the launcher's output and bound helpers that wait for a GUI.
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys,webbrowser; sys.exit(0 if webbrowser.open(sys.argv[1]) else 1)",
                url,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        opened = result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        opened = False
    if not opened:
        print("Open the URL above in your browser.", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Other commands: robogogogo integrations --help; robogogogo package --help.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=["doctor"],
        help="Check installation and local runtime readiness",
    )
    parser.add_argument("--json", action="store_true", help="Doctor: print a shareable JSON report")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Doctor: run the offline recorded-workflow self-test",
    )
    from ..runtime_status import RUNTIME_PROFILES, RUNTIMES

    parser.add_argument(
        "--runtime", choices=RUNTIMES, help="Doctor: test imports in one optional runtime"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--checkout", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument(
        "--check", action="store_true", help="Print installed simulator environments and exit"
    )
    args = parser.parse_args(argv)
    if not 1024 <= args.port <= 65535:
        parser.error("port must be between 1024 and 65535")
    checkout = args.checkout.resolve() if args.checkout else None
    if checkout and not (checkout / "scripts/setup-workbench.sh").is_file():
        parser.error("checkout does not contain the workbench installer")
    workspace = (
        (
            args.workspace
            or (
                checkout / "runs/visual-workbench"
                if checkout
                else Path.home() / ".local/share/robogogogo"
            )
        )
        .expanduser()
        .resolve()
    )
    if args.command == "doctor":
        from ..doctor import run_cli

        return run_cli(
            workspace,
            checkout=checkout,
            runtime=args.runtime,
            self_test=args.self_test,
            as_json=args.json,
        )
    if args.json or args.self_test or args.runtime:
        parser.error("Use doctor with --json, --self-test or --runtime")
    if args.check:
        from ..runtime_status import runtime_inventory

        print(json.dumps(runtime_inventory(workspace, checkout), indent=2))
        return 0
    try:
        url = f"http://127.0.0.1:{args.port}/workbench/"
        # Reuse a matching app before extracting assets or acquiring its lease.
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", args.port))
            except OSError as error:
                if error.errno != errno.EADDRINUSE:
                    raise
                existing = running_workspace(args.port)
                if existing == workspace:
                    try:
                        catalog = local_json(args.port, "/api/workbench/catalog")
                    except TimeoutError:
                        print(
                            "RoboGoGoGo is running, but its catalog did not respond within "
                            "30 seconds. It may be busy reading installed packages. "
                            f"Retry this command or open {url}. "
                            "Active runs and recordings were left intact.",
                            file=sys.stderr,
                        )
                        return 2
                    except (OSError, ValueError, http.client.HTTPException) as error:
                        print(
                            f"The running RoboGoGoGo cannot load its catalog: {error}. "
                            "If the checkout was updated, stop that server with Ctrl+C "
                            "and run this command again. Otherwise inspect its server log. "
                            "Your workspace and recordings are preserved.",
                            file=sys.stderr,
                        )
                        return 2
                    if catalog.get("runtime_profiles") != RUNTIME_PROFILES:
                        print(
                            "The running RoboGoGoGo uses another runtime configuration. "
                            "Wait for active jobs to finish, stop that server with Ctrl+C "
                            "and run this command again. Previous runtime directories "
                            "and recordings are preserved.",
                            file=sys.stderr,
                        )
                        return 2
                    print(
                        f"RoboGoGoGo is already running.\n{url}\nWorkspace: {workspace}",
                        flush=True,
                    )
                    if not args.no_browser:
                        open_browser_url(url)
                    return 0
                if existing is not None:
                    message = (
                        f"Another RoboGoGoGo workspace is already running at {url}\n"
                        f"Workspace: {existing}\nOpen it, or use --port for a different workspace."
                    )
                else:
                    message = (
                        f"Port {args.port} is in use by another service or an unresponsive app. "
                        "Use --port to choose another port."
                    )
                print(message, file=sys.stderr)
                return 2
        import uvicorn

        from .api import create_app

        workspace.mkdir(parents=True, exist_ok=True)
        static = static_directory(workspace)
        print(
            f"\nRoboGoGoGo visual workbench\n{url}\nRuns and environments: {workspace}\nPress Ctrl+C to stop.\n",
            flush=True,
        )
        if not args.no_browser:

            def open_browser():
                for _ in range(60):
                    try:
                        urllib.request.urlopen(url, timeout=1).close()
                        open_browser_url(url)
                        return
                    except OSError:
                        time.sleep(0.5)

            threading.Thread(target=open_browser, daemon=True).start()
        uvicorn.run(
            create_app(workspace=workspace / "jobs", checkout=checkout, static=static),
            host="127.0.0.1",
            port=args.port,
            access_log=False,
        )
        return 0
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        print(f"Workbench: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
