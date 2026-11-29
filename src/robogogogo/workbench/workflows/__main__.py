"""Launch the local visual robotics workflow editor."""

import argparse
import json
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from ...frontend import static_directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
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
    workspace.mkdir(parents=True, exist_ok=True)
    if args.check:
        from .jobs import JobManager

        manager = JobManager(workspace / "jobs", checkout=checkout)
        try:
            print(json.dumps(manager.runtimes(), indent=2))
        finally:
            manager.close()
        return 0
    try:
        import uvicorn

        from .api import create_app

        static = static_directory(workspace)
        # Check the port before acquiring a workspace lease or starting a browser.
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", args.port))
            except OSError:
                parser.error(
                    f"port {args.port} is already in use; choose --port or open the existing workbench"
                )
        url = f"http://127.0.0.1:{args.port}/workbench/"
        print(
            f"\nRoboGoGoGo visual workbench\n{url}\nRuns and environments: {workspace}\nPress Ctrl+C to stop.\n",
            flush=True,
        )
        if not args.no_browser:

            def open_browser():
                for _ in range(60):
                    try:
                        urllib.request.urlopen(url, timeout=1).close()
                        webbrowser.open(url)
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
