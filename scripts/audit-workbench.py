"""Exercise every shipped environment and workflow through the live local API.

This is an engineering smoke audit, not a benchmark. Short rollouts prove
initialization, actions, recording and playback; they do not prove task skill.
The report is updated after each case and can resume after fixes.
"""

import argparse
import base64
import copy
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import numpy as np
from PIL import Image


def request(base, path, value=None, *, request_id=None):
    data = json.dumps(value).encode() if value is not None else None
    headers = {"Content-Type": "application/json"} if data else {}
    if request_id:
        headers["Idempotency-Key"] = request_id
    req = urllib.request.Request(base + "/api/workbench" + path, data=data, headers=headers)
    # Read-only polling may be retried under disk/memory pressure. A timed-out
    # submission is recovered by its ID; it is never blindly submitted again.
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                return json.load(response)
        except urllib.error.HTTPError:
            raise
        except (OSError, TimeoutError):
            if data is not None:
                if request_id:
                    try:
                        return request(base, "/jobs/" + request_id)
                    except (OSError, TimeoutError):
                        pass
                raise
            if attempt == 2:
                raise
            time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8765")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument(
        "--seed", type=int, help="Override preset/template seeds (default: preserve them)"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument(
        "--case", action="append", help="Run only these environment/ or workflow/ case IDs"
    )
    parser.add_argument(
        "--skip-models",
        action="store_true",
        help="Check environments and non-model workflows; run models separately at full budget",
    )
    parser.add_argument(
        "--models-only", action="store_true", help="Run only workflows with pretrained models"
    )
    parser.add_argument(
        "--models-first",
        action="store_true",
        help="Check model workflows before remaining environment-only cases",
    )
    args = parser.parse_args()
    if args.models_only and args.skip_models:
        parser.error("Choose --models-only or --skip-models")
    catalog = request(args.base, "/catalog")
    base = next(t["graph"] for t in catalog["templates"] if t["id"] == "policy")
    cases = []
    for preset in catalog["presets"]:
        graph = copy.deepcopy(base)
        graph["name"] = "Environment audit · " + preset["id"]
        next(n for n in graph["nodes"] if n["type"] == "task")["parameters"] = {
            "preset": preset["id"]
        }
        for node in graph["nodes"]:
            if node["type"] == "goal":
                node["parameters"]["text"] = preset["config"]["instruction"]
        cases.append(("environment/" + preset["id"], graph))
    for template in catalog["templates"]:
        graph = copy.deepcopy(template["graph"])
        graph["name"] = "Workflow audit · " + template["id"]
        cases.append(("workflow/" + template["id"], graph))
    if args.skip_models:
        cases = [
            item for item in cases if not any(node["type"] == "model" for node in item[1]["nodes"])
        ]
    if args.models_only:
        cases = [
            item for item in cases if any(node["type"] == "model" for node in item[1]["nodes"])
        ]
    if args.models_first:
        cases.sort(key=lambda item: not any(node["type"] == "model" for node in item[1]["nodes"]))
    if args.case:
        unknown = set(args.case) - {key for key, _ in cases}
        if unknown:
            parser.error("Unknown or excluded cases: " + ", ".join(sorted(unknown)))
        cases = [item for item in cases if item[0] in args.case]
    report = (
        json.loads(args.output.read_text())
        if args.output.exists()
        else {
            "schema": "robogogogo-native-workbench-audit-v1",
            "cases": {},
            "scope": "All shipped preset and workflow IDs; short native integration rollouts, not benchmark performance.",
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(args.output)

    for key, graph in cases:
        previous = report["cases"].get(key)
        if previous and (
            previous.get("status") == "passed"
            or (previous.get("status") == "failed" and not args.retry_failed)
        ):
            continue
        for node in graph["nodes"]:
            if node["type"] == "rollout":
                node["parameters"]["steps"] = args.steps
                if args.seed is not None:
                    node["parameters"]["seeds"] = [args.seed]
        case_base = (
            previous.get("base", args.base)
            if previous and previous.get("status") == "running"
            else args.base
        )
        row = {
            "base": case_base,
            "status": "running",
            "steps_requested": args.steps,
            "seeds_requested": [
                seed
                for node in graph["nodes"]
                if node["type"] == "rollout"
                for seed in node["parameters"].get("seeds", [0])
            ],
            "started_at": time.time(),
        }
        row["submission_id"] = uuid.uuid4().hex
        report["cases"][key] = row
        save()
        try:
            # Resume an interrupted auditor without submitting duplicate native jobs.
            identity = (
                previous.get("job") if previous and previous.get("status") == "running" else None
            )
            job = (
                request(case_base, "/jobs/" + identity)
                if identity
                else request(case_base, "/jobs", graph, request_id=row["submission_id"])
            )
            row["job"] = job["id"]
            save()
            print(f"{key}: {job['id']}", flush=True)
            deadline = time.monotonic() + 2400
            while job["status"] in ("queued", "running"):
                if time.monotonic() > deadline:
                    raise RuntimeError("Native workflow exceeded 40 minutes")
                time.sleep(5)
                job = request(case_base, "/jobs/" + job["id"])
            row["job_status"] = job["status"]
            if job["status"] != "succeeded":
                raise RuntimeError(job.get("error") or job["status"])
            recordings = request(case_base, "/jobs/" + job["id"] + "/recordings")
            row["recordings"] = recordings
            row["cameras"] = []
            for recording in recordings:
                query = urllib.parse.urlencode(
                    {"path": recording["path"], "index": recording["steps"]}
                )
                packet = request(case_base, "/jobs/" + job["id"] + "/frame?" + query)
                if not packet["available"]:
                    raise RuntimeError("Recorded frame unavailable")
                images = packet["observation"]["images"]
                row["cameras"].append(list(images))
                stats = {}
                for camera_index, (camera, payload) in enumerate(images.items()):
                    raw = base64.b64decode(payload.split(",", 1)[-1])
                    with Image.open(io.BytesIO(raw)) as image:
                        array = np.asarray(image.convert("RGB"), dtype=float)
                    spread = float(array.std())
                    neighbor = float(np.abs(np.diff(array, axis=0)).mean())
                    if spread < 1 or neighbor > 60:
                        raise RuntimeError(f"Invalid or corrupted recorded camera: {camera}")
                    stats[camera] = {
                        "standard_deviation": spread,
                        "vertical_neighbor_difference": neighbor,
                    }
                    folder = args.output.parent / "cameras"
                    folder.mkdir(exist_ok=True)
                    (folder / (key.replace("/", "--") + f"-{camera_index}.jpg")).write_bytes(raw)
                row.setdefault("camera_statistics", []).append(stats)
            # Runtime receipts and prepared model metadata remain in each job's artifacts.
            row["status"] = "passed"
            print(f"{key}: passed", flush=True)
        except Exception as error:
            row.update(status="failed", error=str(error))
            print(f"{key}: FAILED: {error}", flush=True)
        row["finished_at"] = time.time()
        save()
    counts = {
        status: sum(row["status"] == status for row in report["cases"].values())
        for status in ("passed", "failed", "running")
    }
    report["counts"] = counts
    save()
    print(json.dumps(counts), flush=True)
    return int(bool(counts["failed"] or counts["running"]))


if __name__ == "__main__":
    raise SystemExit(main())
