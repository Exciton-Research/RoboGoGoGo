"""Cancellable workflow readiness check, independent of short UI health probes."""

import argparse
import json
from pathlib import Path

from ..runtime_status import RUNTIMES, inspect_runtime

WORKFLOW_METADATA_TIMEOUT = 120


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True)
    parser.add_argument("--runtime", choices=RUNTIMES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        f"[runtime] Checking {args.runtime} package versions "
        f"(up to {WORKFLOW_METADATA_TIMEOUT}s); no packages are changed.",
        flush=True,
    )
    result = inspect_runtime(args.python, args.runtime, metadata_timeout=WORKFLOW_METADATA_TIMEOUT)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"[runtime] {args.runtime}: {result['state']}. {result['message']}", flush=True)


if __name__ == "__main__":
    main()
