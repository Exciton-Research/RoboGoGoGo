"""Manage local portable packages without launching the workbench."""

import argparse
import json
from pathlib import Path

from robogogogo_sdk.bundles import verify_bundle
from robogogogo_sdk.packages import data_formats, verify_package

from .compiler import compile_workflow
from .store import PackageStore


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.home() / ".local/share/robogogogo")
    sub = parser.add_subparsers(dest="operation", required=True)
    p = sub.add_parser("inspect")
    p.add_argument("path", type=Path)
    p = sub.add_parser("install")
    p.add_argument("path", type=Path)
    p.add_argument("--max-gb", type=float, default=2)
    sub.add_parser("list")
    sub.add_parser("formats", help="Show shared formats, storage locations and import routes")
    for action in ("export", "workflow"):
        p = sub.add_parser(action)
        p.add_argument("--id", required=True)
        p.add_argument("--version", required=True)
        p.add_argument("--output", required=True, type=Path)
        if action == "export":
            p.add_argument(
                "--include-dependencies",
                action="store_true",
                help="Export a self-contained dependency bundle",
            )
    p = sub.add_parser("from-release")
    p.add_argument("--release", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--id", required=True)
    p.add_argument("--version", default="0.1.0")
    p.add_argument("--kind", choices=["workflow", "environment", "policy"], default="workflow")
    p.add_argument(
        "--evaluation", action="store_true", help="Use the release's recorded seeds and step cap"
    )
    args = parser.parse_args(argv)
    try:
        if args.operation == "formats":
            result = data_formats()
        elif args.operation == "inspect":
            result = (
                verify_bundle(args.path)
                if (args.path / "bundle.json").is_file()
                else verify_package(args.path)
            )
        elif args.operation == "from-release":
            from .builders import from_release

            result = from_release(
                args.release,
                args.output,
                identity=args.id,
                package_version=args.version,
                kind=args.kind,
                evaluation=args.evaluation,
            )
        else:
            store = PackageStore(args.workspace)
            if args.operation == "install":
                result = store.install(args.path, max_gb=args.max_gb)
            elif args.operation == "list":
                result = store.list()
            else:
                package = store.get(args.id, args.version)
                if args.operation == "export":
                    result = {
                        "output": str(
                            store.export(
                                package["sha256"],
                                args.output,
                                include_dependencies=args.include_dependencies,
                            )
                        )
                    }
                else:
                    result = compile_workflow(store, package)
                    with args.output.open("x") as output:
                        output.write(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(2, f"Package: {error}\n")
