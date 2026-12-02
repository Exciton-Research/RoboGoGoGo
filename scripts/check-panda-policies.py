"""Qualify released Panda actors through fresh workbench runs and native recordings.

Creates a new output workspace. Managed setup/downloads follow normal workflow
behavior; existing runtimes and caches can be reused. Task failure is recorded
separately from execution failure. This is a small integration qualification,
not reproduction of the publisher's v1 benchmark.
"""

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from robogogogo.workbench.episodes import Episode
from robogogogo.workbench.workflows.graph import templates
from robogogogo.workbench.workflows.jobs import JobManager


def inspect_recordings(directory, seeds):
    rows = []
    for path in sorted(directory.rglob("task-*-seed-*.zip")):
        episode = Episode(path)
        if not episode.data["success_known"].all():
            raise ValueError(f"Missing native success feedback: {path}")
        frame_hashes = []
        for index in (0, episode.steps // 2, episode.steps):
            frame = episode.images(index)["scene"]
            if frame.shape != (320, 480, 3) or frame.dtype != np.uint8 or np.ptp(frame) == 0:
                raise ValueError(f"Invalid camera pixels: {path}, frame {index}")
            frame_hashes.append(hashlib.sha256(frame.tobytes()).hexdigest())
        if frame_hashes[0] == frame_hashes[-1]:
            raise ValueError(f"Camera did not change across the attempt: {path}")
        rows.append(
            {
                "seed": episode.manifest["seed"],
                "success": bool(episode.summary()["success"]),
                "steps": episode.steps,
                "target": episode.data["state"][0, 3:6].tolist(),
                "initial_object_z": float(episode.data["state"][0, 2]),
                "final_object_z": float(episode.data["state"][-1, 2]),
                "archive": str(path.relative_to(directory)),
                "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "first_middle_last_rgb_sha256": frame_hashes,
            }
        )
    if sorted(row["seed"] for row in rows) != sorted(seeds):
        raise ValueError("Missing or duplicate seed recordings")
    return sorted(rows, key=lambda row: row["seed"])


def compare_qualification(candidate, reference):
    """Gate a runtime change against the same checkpoint, goals, seeds and outcomes."""
    identities = ("config_sha256", "source_checkpoint_sha256", "converted_actor_sha256")
    current = {row["seed"]: row for row in candidate["rows"]}
    previous = {row["seed"]: row for row in reference["rows"]}
    seeds_match = bool(current) and (
        len(current) == len(candidate["rows"])
        and len(previous) == len(reference["rows"])
        and set(current) == set(candidate["seeds"])
        and set(previous) == set(reference["seeds"])
        and current.keys() <= previous.keys()
    )
    checks = {
        "recipe_matches": candidate["recipe"] == reference["recipe"],
        "checkpoint_and_binding_match": all(
            candidate["model_identity"].get(key)
            and candidate["model_identity"][key] == reference["model_identity"].get(key)
            for key in identities
        ),
        "unique_matched_seeds": seeds_match,
        "numeric_goals_match": seeds_match
        and all(
            np.allclose(row["target"], previous[seed]["target"], rtol=0, atol=1e-8)
            for seed, row in current.items()
        ),
        "native_outcomes_match": seeds_match
        and all(
            type(row["success"]) is bool and row["success"] == previous[seed]["success"]
            for seed, row in current.items()
        ),
        "step_counts_match": seeds_match
        and all(row["steps"] == previous[seed]["steps"] for seed, row in current.items()),
    }
    return {"status": "passed" if all(checks.values()) else "failed", "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output workspace")
    parser.add_argument("--seed", type=int, action="append", help="Repeat; default seeds 0–19")
    parser.add_argument(
        "--recipe", action="append", choices=("sb3-panda-push", "sb3-panda-pick-place")
    )
    parser.add_argument(
        "--compare-to", type=Path, help="Gate results against a retained qualification JSON"
    )
    parser.add_argument("--timeout", type=float, default=900, help="Seconds per workflow")
    args = parser.parse_args()
    seeds = list(range(20)) if args.seed is None else args.seed
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0 or args.timeout <= 0:
        parser.error("Choose unique nonnegative seeds and a positive timeout")
    references = {}
    if args.compare_to:
        references = {
            group["recipe"]: group for group in json.loads(args.compare_to.read_text())["groups"]
        }
        if not set(args.recipe or ("sb3-panda-push", "sb3-panda-pick-place")) <= references.keys():
            parser.error("The reference report must contain each requested policy")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    checkout = Path(__file__).resolve().parents[1]
    manager = JobManager(output / "jobs", checkout=checkout)
    groups = []
    try:
        for identity in args.recipe or ("sb3-panda-push", "sb3-panda-pick-place"):
            graph = copy.deepcopy(next(t["graph"] for t in templates() if t["id"] == identity))
            next(n for n in graph["nodes"] if n["type"] == "rollout")["parameters"]["seeds"] = seeds
            job = manager.submit(graph)
            print(f"Started {identity}: {job['id']}", flush=True)
            deadline = time.monotonic() + args.timeout
            while job["status"] in ("queued", "running") and time.monotonic() < deadline:
                time.sleep(0.5)
                job = manager.get(job["id"])
            if job["status"] != "succeeded":
                manager.cancel(job["id"])
                raise RuntimeError(f"Workflow failed or timed out: {job['id']}; see its run.log")
            directory = manager.root / job["id"]
            rows = inspect_recordings(directory, seeds)
            groups.append(
                {
                    "recipe": identity,
                    "job": job["id"],
                    "status": job["status"],
                    "seeds": seeds,
                    "successes": sum(row["success"] for row in rows),
                    "trials": len(rows),
                    "rows": rows,
                    "model_identity": json.loads((directory / "model/model.json").read_text())[
                        "identity"
                    ],
                }
            )
            if references:
                groups[-1]["reference_comparison"] = compare_qualification(
                    groups[-1], references[identity]
                )
                groups[-1]["reference_report_sha256"] = hashlib.sha256(
                    args.compare_to.read_bytes()
                ).hexdigest()
            (output / "validation.json").write_text(json.dumps({"groups": groups}, indent=2) + "\n")
            if references and groups[-1]["reference_comparison"]["status"] != "passed":
                raise RuntimeError(
                    f"Qualification differs from the reference: {identity}; retained validation.json contains the failing checks"
                )
            print(
                f"Native successes: {groups[-1]['successes']}/{len(rows)}; all attempts retained",
                flush=True,
            )
    finally:
        manager.close()


if __name__ == "__main__":
    main()
