"""Execute exported workflow graphs through the same job engine as the GUI."""

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from .workflows.graph import validate_graph
from .workflows.jobs import ACTIVE, JobManager


def run_workflow(graph, *, workspace, server=None, check=False):
    graph, order = validate_graph(graph)
    if check:
        return {"valid": True, "name": graph["name"], "execution_order": order, "graph": graph}
    manager = None
    if server:
        from urllib.parse import urlparse

        parsed = urlparse(server)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username
            or parsed.password
        ):
            raise ValueError("Use a workbench base URL without embedded credentials")
        base = server.rstrip("/") + "/api/workbench"

        def request(path, body=None):
            payload = None if body is None else json.dumps(body).encode()
            try:
                with urllib.request.urlopen(
                    urllib.request.Request(
                        base + path, data=payload, headers={"Content-Type": "application/json"}
                    ),
                    timeout=30,
                ) as response:
                    return json.load(response)
            except urllib.error.HTTPError as error:
                raise ValueError(
                    f"Workbench server returned HTTP {error.code}; inspect its GUI or run logs"
                ) from None

        job = request("/jobs", graph)

        def read():
            return request("/jobs/" + job["id"])

        def cancel():
            return request("/jobs/" + job["id"] + "/cancel", {})
    else:
        # Editable source installs can hide direct_url.json behind src/*.egg-info.
        checkout = Path(__file__).resolve().parents[3]
        if not (checkout / "scripts/setup-workbench.sh").is_file():
            checkout = None
        manager = JobManager(Path(workspace) / "jobs", checkout=checkout)
        try:
            job = manager.submit(graph)
        except BaseException:
            manager.close()
            raise

        def read():
            return manager.get(job["id"])

        def cancel():
            return manager.cancel(job["id"])

    previous, last_update = None, 0.0
    try:
        while True:
            job = read()
            state = [(name, node["status"], node["message"]) for name, node in job["nodes"].items()]
            if state != previous or time.monotonic() - last_update >= 10:
                for name, status, message in state:
                    if status in ("running", "failed"):
                        print(f"[{name}] {status}: {message}", file=sys.stderr, flush=True)
                previous, last_update = state, time.monotonic()
            if job["status"] not in ACTIVE:
                return job
            time.sleep(0.25)
    except KeyboardInterrupt:
        cancel()
        raise
    finally:
        if manager is not None:
            manager.close()
