"""Reset a real native robot/environment and publish its initial camera observation."""

import argparse
import json
import sys
from pathlib import Path

from ..backends import make_environment
from ..contracts import TaskConfig
from ..live import ScenePublisher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    config = TaskConfig.from_dict(json.loads(args.config.read_text()))
    print(
        f"[scene] Creating {config.task}; initializing physics and cameras.",
        file=sys.stderr,
        flush=True,
    )
    env = make_environment(config)
    try:
        observation = env.reset(args.seed)
        ScenePublisher(args.output).publish(
            env.spec, observation, phase="ready", seed=args.seed, force=True
        )
        print(
            "[scene] Environment ready. Native camera/state preview published.",
            file=sys.stderr,
            flush=True,
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
