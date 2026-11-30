"""Run or resume the same evaluation used by the GUI."""

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from .workflows.evaluations import EVALUATION_ACTIVE, EvaluationManager, plan_evaluation
from .workflows.jobs import ACTIVE, JobManager


def run_evaluation(specification, *, workspace, server=None, resume=None, check=False):
    plan = plan_evaluation(specification)
    if check:
        return dict(valid=True, **plan)
    jobs, manager = None, None
    if server:
        parsed = urlparse(server)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Use a workbench base URL without credentials, query or fragment")

        def request(path, body=None):
            payload = None if body is None else json.dumps(body).encode()
            try:
                with urllib.request.urlopen(
                    urllib.request.Request(
                        server.rstrip("/") + "/api/workbench/evaluations" + path,
                        data=payload,
                        headers={"Content-Type": "application/json"},
                    ),
                    timeout=30,
                ) as response:
                    return json.load(response)
            except urllib.error.HTTPError as error:
                detail = json.loads(error.read()).get("detail", f"HTTP {error.code}")
                raise ValueError(str(detail)) from None

        def read(identity):
            return request("/" + identity)

        def cancel(identity):
            return request("/" + identity + "/cancel", {})

        def start():
            return (
                request("/" + resume + "/resume", {})
                if resume
                else request("", plan["specification"])
            )
    else:
        checkout = Path(__file__).resolve().parents[3]
        jobs = JobManager(
            Path(workspace) / "jobs",
            checkout=checkout if (checkout / "scripts/setup-workbench.sh").is_file() else None,
        )
        manager = EvaluationManager(jobs)
        read, cancel = manager.get, manager.cancel

        def start():
            return manager.resume(resume) if resume else manager.submit(plan["specification"])

    identity = None
    try:
        if resume and read(resume)["sha256"] != plan["sha256"]:
            raise ValueError(
                "The specification differs from the stored evaluation; create a new evaluation"
            )
        value = start()
        identity, previous, last = value["id"], None, 0.0
        while True:
            value = read(identity)
            state = (value["status"], tuple(c["status"] for c in value["cells"]))
            if state != previous or time.monotonic() - last >= 10:
                active = next((c for c in value["cells"] if c["status"] in ACTIVE), {})
                print(
                    f"[evaluation {identity[:8]}] {value['status']} · {value['completed_cases']}/{len(value['cells'])} cases · {active.get('policy', '')} {active.get('environment', '')}",
                    file=sys.stderr,
                    flush=True,
                )
                previous, last = state, time.monotonic()
            if value["status"] not in EVALUATION_ACTIVE:
                return value
            time.sleep(0.5)
    except KeyboardInterrupt:
        if identity:
            cancel(identity)
        raise
    finally:
        if manager:
            manager.close()
        if jobs:
            jobs.close()
