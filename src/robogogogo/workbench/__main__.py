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
    evaluate = commands.add_parser(
        "evaluate", help="Run or resume a task × policy × seed evaluation"
    )
    evaluate.add_argument("specification", type=Path)
    evaluate.add_argument("--workspace", type=Path, default=Path("runs/workbench/evaluation"))
    evaluate.add_argument("--server", help="Use an existing workbench and its job history")
    evaluate.add_argument("--resume", help="Resume a cancelled or interrupted evaluation ID")
    evaluate.add_argument(
        "--check", action="store_true", help="Validate all pairings without setup or execution"
    )
    catalog = commands.add_parser(
        "catalog", help="List an installed backend's native tasks and robots"
    )
    catalog.add_argument(
        "backend", choices=["robosuite", "gymnasium", "libero", "maniskill", "robocasa"]
    )
    assets = commands.add_parser("download-assets", help="Download native simulator assets locally")
    assets.add_argument("backend", choices=["libero", "maniskill", "robocasa"])
    assets.add_argument("--asset", action="append", default=[])
    run = commands.add_parser("run", help="Evaluate a policy and collect aligned episodes")
    run.add_argument("--config", type=Path, action="append", required=True)
    run.add_argument("--seed", type=int, action="append")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--max-steps", type=int)
    run.add_argument(
        "--instruction", help="Goal sent to the policy; native task success checks remain unchanged"
    )
    run.add_argument(
        "--live-output", type=Path, help="Publish current RGB/state to an atomic scene JSON file"
    )
    run.add_argument("--plan", type=Path, help="Validated budgeted instruction plan JSON")
    run.add_argument("--record", action=argparse.BooleanOptionalAction, default=True)
    policies = run.add_mutually_exclusive_group()
    policies.add_argument(
        "--policy", default="random", help="motion, random, zero, or module:factory"
    )
    policies.add_argument(
        "--policy-command",
        nargs=argparse.REMAINDER,
        help="Model process argument list; this must be the final option",
    )
    run.add_argument("--policy-timeout", type=float, default=60)
    harness = commands.add_parser("harness-run", help="Run AllenAI VLA Evaluation Harness locally")
    harness.add_argument("--config", type=Path, required=True)
    harness.add_argument("--seed", type=int, action="append")
    harness.add_argument("--episodes-per-task", type=int, default=1)
    harness.add_argument("--output", type=Path, required=True)
    harness.add_argument("--max-steps", type=int)
    harness.add_argument("--policy-timeout", type=float, default=60)
    harness_policies = harness.add_mutually_exclusive_group()
    harness_policies.add_argument("--policy", default="zero")
    harness_policies.add_argument("--policy-command", nargs=argparse.REMAINDER)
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
    compare = commands.add_parser(
        "compare", help="Compare 2–8 fresh runs and their experimental conditions"
    )
    compare.add_argument("directories", type=Path, nargs="+")
    compare.add_argument("--output", type=Path, required=True)
    workflow = commands.add_parser(
        "workflow", help="Validate or run an exported GUI workflow without rebuilding it"
    )
    workflow.add_argument("graph", type=Path)
    workflow.add_argument("--workspace", type=Path, default=Path("runs/workbench/headless"))
    workflow.add_argument(
        "--server", help="Submit to an existing workbench, for example http://127.0.0.1:8765"
    )
    workflow.add_argument(
        "--check",
        action="store_true",
        help="Validate configuration only; no setup, download or execution",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "evaluate":
            from .evaluation_run import run_evaluation

            result = run_evaluation(
                json.loads(args.specification.read_text()),
                workspace=args.workspace,
                server=args.server,
                resume=args.resume,
                check=args.check,
            )
            print(json.dumps(result, indent=2, allow_nan=False))
            return (
                0
                if args.check
                or (
                    result["status"] == "completed"
                    and not any(c["status"] != "succeeded" for c in result["cells"])
                )
                else 1
            )
        elif args.command == "workflow":
            from .workflow_run import run_workflow

            result = run_workflow(
                json.loads(args.graph.read_text()),
                workspace=args.workspace,
                server=args.server,
                check=args.check,
            )
            print(json.dumps(result, indent=2, allow_nan=False))
            return 0 if args.check or result["status"] == "succeeded" else 1
        elif args.command == "compare":
            from .comparison import write_comparison

            result = write_comparison(args.directories, args.output)
        elif args.command == "backends":
            result = providers()
        elif args.command == "catalog":
            if args.backend in ("libero", "maniskill"):
                from importlib import import_module

                result = import_module(f"robogogogo.workbench.{args.backend}_backend").catalog()
            elif args.backend in ("robosuite", "robocasa"):
                from importlib.metadata import version

                if args.backend == "robocasa":
                    import robocasa

                import robosuite

                result = dict(
                    tasks=sorted(
                        robocasa.ALL_KITCHEN_ENVIRONMENTS
                        if args.backend == "robocasa"
                        else robosuite.ALL_ENVIRONMENTS
                    ),
                    robots=sorted(robosuite.ALL_ROBOTS),
                    version=version("robocasa")
                    if args.backend == "robocasa"
                    else robosuite.__version__,
                    note="Catalog registrations; task and robot compatibility is checked at reset.",
                )
            else:
                import gymnasium

                result = dict(tasks=sorted(gymnasium.registry), version=gymnasium.__version__)
        elif args.command == "download-assets":
            from .assets import download_assets

            result = download_assets(args.backend, args.asset)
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
                live_output=args.live_output,
                policy_instruction=args.instruction,
                plan=json.loads(args.plan.read_text()) if args.plan else None,
            )
            print(json.dumps(result, indent=2, allow_nan=False))
            return 1 if result["errors"] else 0
        elif args.command == "harness-run":
            from vla_eval.api import evaluate

            from .harness import WorkbenchBenchmark, WorkbenchPolicyServer

            if args.episodes_per_task < 1:
                raise ValueError("episodes-per-task must be positive")
            config = json.loads(args.config.read_text())
            if args.max_steps is not None:
                config["max_steps"] = args.max_steps
            seeds = args.seed or [0]
            benchmark = WorkbenchBenchmark(config, seeds=seeds)
            try:
                spec = benchmark._ensure_spec()
            finally:
                benchmark.cleanup()
            args.output.mkdir(parents=True, exist_ok=False)
            native = args.output.resolve() / "episodes"
            evaluation = dict(
                render="gpu",
                output_dir=str(args.output.resolve()),
                benchmarks=[
                    dict(
                        benchmark="robogogogo.workbench.harness:WorkbenchBenchmark",
                        mode="sync",
                        paced=False,
                        episodes_per_task=args.episodes_per_task,
                        params=dict(config=config, seeds=seeds, recordings_dir=str(native)),
                    )
                ],
            )
            (args.output / "harness-config.json").write_text(
                json.dumps(evaluation, indent=2) + "\n"
            )
            result = evaluate(
                WorkbenchPolicyServer(
                    spec,
                    policy=args.policy,
                    policy_command=args.policy_command,
                    policy_timeout=args.policy_timeout,
                ),
                evaluation,
                docker=False,
            )
            (args.output / "harness-results.json").write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps(result, indent=2, allow_nan=False))
            # Harness persists per-episode errors instead of raising them.
            return 1 if any(item.get("num_errors", 0) for item in result) else 0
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
    except (
        ValueError,
        TypeError,
        KeyError,
        ImportError,
        OSError,
        RuntimeError,
        zipfile.BadZipFile,
    ) as error:
        print(f"Workbench: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
