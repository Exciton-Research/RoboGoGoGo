"""Run native conformance using each simulator's existing isolated interpreter.

This local check creates a new output directory and preserves every case's log,
configuration, report and recording. It does not install or modify runtimes.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

from robogogogo.workbench.runtime_status import runtime_python
from robogogogo.workbench.workflows.graph import presets

EXECUTABLE = ("genesis", "metaworld", "gym-robotics", "playground")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", action="append", choices=EXECUTABLE)
    parser.add_argument("--preset", action="append", help="Check only these exact scene IDs")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--timeout", type=float, default=900, help="Seconds per scene, including cold compilation"
    )
    args = parser.parse_args()
    if not 1 <= args.steps <= 400 or not 0 <= args.seed < 2**32 or args.timeout <= 0:
        parser.error("Choose 1–400 steps, a valid seed and a positive timeout")
    selected = [p for p in presets() if p["config"]["backend"] in (args.backend or EXECUTABLE)]
    if args.preset:
        missing = set(args.preset) - {p["id"] for p in selected}
        if missing:
            parser.error(
                "Unknown scene IDs for the selected backends: " + ", ".join(sorted(missing))
            )
        selected = [p for p in selected if p["id"] in args.preset]
    if not selected:
        parser.error("No built-in manipulation scenes selected")
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for scene in selected:
        directory = output / scene["id"]
        directory.mkdir()
        config = directory / "config.json"
        config.write_text(json.dumps(scene["config"], indent=2) + "\n")
        python, origin = runtime_python(output, root, scene["config"]["backend"])
        command = [
            python,
            "-m",
            "robogogogo",
            "integrations",
            "check-environment",
            "--config",
            str(config),
            "--output",
            str(directory / "check"),
            "--steps",
            str(args.steps),
            "--seed",
            str(args.seed),
        ]
        environment = {
            **os.environ,
            "PYTHONPATH": str(root / "src"),
            "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl"),
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
        }
        timed_out = False
        with (directory / "run.log").open("w") as log:
            try:
                result = subprocess.run(
                    command,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=args.timeout,
                )
                code = result.returncode
            except (subprocess.TimeoutExpired, OSError) as error:
                log.write(f"{type(error).__name__}: {error}\n")
                timed_out = isinstance(error, subprocess.TimeoutExpired)
                code = -1
        report = directory / "check/report.json"
        value = (
            json.loads(report.read_text())
            if report.is_file()
            else {"status": "failed", "error": "Inspect retained run.log"}
        )
        row = {
            "preset": scene["id"],
            "backend": scene["config"]["backend"],
            "runtime_origin": origin,
            "exit_code": code,
            "timed_out": timed_out,
            "status": value["status"],
            "report": str(report.relative_to(output)),
            "error": value.get("error"),
        }
        results.append(row)
        (output / "validation.json").write_text(json.dumps({"cases": results}, indent=2) + "\n")
        print(f"{scene['id']}: {row['status']}", flush=True)
    return 0 if all(row["status"] == "passed" and row["exit_code"] == 0 for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
