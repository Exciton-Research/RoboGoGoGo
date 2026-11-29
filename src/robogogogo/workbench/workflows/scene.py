"""Reset a real native robot/environment and publish its initial camera observation."""

import argparse
import json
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
    env = make_environment(TaskConfig.from_dict(json.loads(args.config.read_text())))
    try:
        observation = env.reset(args.seed)
        ScenePublisher(args.output).publish(
            env.spec, observation, phase="ready", seed=args.seed, force=True
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
