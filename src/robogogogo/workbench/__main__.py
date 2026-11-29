"""Command-line entry point for backend-neutral evaluation and data collection."""

import argparse
import json
import sys
import zipfile
from pathlib import Path

from .backends import providers
from .contracts import TaskConfig
from .episodes import Episode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("backends", help="List built-in and installed environment plugins")
    catalog = commands.add_parser(
        "catalog", help="List an installed backend's native tasks and robots"
    )
    catalog.add_argument("backend", choices=["robosuite", "gymnasium"])
    run = commands.add_parser("run", help="Evaluate a policy and collect aligned episodes")
    run.add_argument("--config", type=Path, action="append", required=True)
    run.add_argument("--seed", type=int, action="append")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--max-steps", type=int)
    run.add_argument("--record", action=argparse.BooleanOptionalAction, default=True)
    policies = run.add_mutually_exclusive_group()
    policies.add_argument("--policy", default="random", help="random, zero, or module:factory")
    policies.add_argument(
        "--policy-command",
        nargs=argparse.REMAINDER,
        help="Model process argument list; this must be the final option",
    )
    run.add_argument("--policy-timeout", type=float, default=60)
    inspect = commands.add_parser("inspect", help="Validate an episode and summarize its contents")
    inspect.add_argument("episode", type=Path)
    inspect.add_argument("--frame", type=int)
    inspect.add_argument("--images-dir", type=Path)
    export = commands.add_parser(
        "export-lerobot", help="Export compatible episodes using the LeRobot SDK"
    )
    export.add_argument("episodes", type=Path, nargs="+")
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--repo-id", default="local/robogogogo")
    export.add_argument(
        "--videos", action="store_true", help="Encode videos instead of embedded images"
    )
    report = commands.add_parser("report", help="Create an offline interactive run inspector")
    report.add_argument("directory", type=Path)
    report.add_argument("--output", type=Path, required=True)
    report.add_argument("--camera-samples", type=int, default=120)
    args = parser.parse_args(argv)
    try:
        if args.command == "backends":
            result = providers()
        elif args.command == "catalog":
            if args.backend == "robosuite":
                import robosuite

                result = dict(
                    tasks=sorted(robosuite.ALL_ENVIRONMENTS),
                    robots=sorted(robosuite.ALL_ROBOTS),
                    version=robosuite.__version__,
                    note="Catalog entries are backend registrations, not validated task/robot combinations.",
                )
            else:
                import gymnasium

                result = dict(tasks=sorted(gymnasium.registry), version=gymnasium.__version__)
        elif args.command == "run":
            from .runner import run_suite

            configs = [TaskConfig.from_dict(json.loads(path.read_text())) for path in args.config]
            result = run_suite(
                configs,
                args.seed or [0],
                args.output,
                policy=args.policy,
                policy_command=args.policy_command,
                policy_timeout=args.policy_timeout,
                record=args.record,
                max_steps=args.max_steps,
            )
            print(json.dumps(result, indent=2, allow_nan=False))
            return 1 if result["errors"] else 0
        elif args.command == "inspect":
            episode = Episode(args.episode)
            result = {**episode.summary(), "manifest": episode.manifest}
            if args.frame is not None:
                if not 0 <= args.frame <= episode.steps:
                    raise ValueError("Frame index is outside this episode")
                index = args.frame
                result["frame"] = {
                    "index": index,
                    "timestamp": float(episode.data["timestamp"][index]),
                    "state": dict(
                        zip(episode.spec.state_names, episode.data["state"][index].tolist())
                    ),
                    "action": episode.data["action"][index].tolist()
                    if index < episode.steps
                    else None,
                }
            if args.images_dir is not None:
                from PIL import Image

                images = episode.images(args.frame if args.frame is not None else 0)
                args.images_dir.mkdir(parents=True, exist_ok=False)
                for index, image in enumerate(images.values()):
                    Image.fromarray(image).save(args.images_dir / f"camera-{index}.png")
        elif args.command == "report":
            from .report import create_report

            result = create_report(args.directory, args.output, camera_samples=args.camera_samples)
        else:
            from .lerobot_export import export_dataset

            result = export_dataset(
                args.episodes, args.output, repo_id=args.repo_id, videos=args.videos
            )
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, TypeError, KeyError, ImportError, OSError, zipfile.BadZipFile) as error:
        print(f"Workbench: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
