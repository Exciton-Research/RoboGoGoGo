"""Asset preparation in the native runtime, avoiding imports in the UI process."""

import argparse
import os
from pathlib import Path

from ..assets import download_assets


def maniskill_asset_ids(task, robots):
    from mani_skill.utils.registration import REGISTERED_ENVS

    if task and task not in REGISTERED_ENVS:
        raise ValueError(f"Unknown ManiSkill task: {task}")
    return list(
        dict.fromkeys([*robots, *(REGISTERED_ENVS[task].asset_download_ids if task else [])])
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["libero", "maniskill", "robocasa"])
    parser.add_argument("robots", nargs="*")
    parser.add_argument("--task")
    args = parser.parse_args()
    backend, robots = args.backend, args.robots
    if backend == "libero":
        from ..libero_backend import libero_assets_ready, prepare_libero

        libero = prepare_libero()
        root = Path(os.environ["ROBOGOGOGO_LIBERO_ASSETS"])
        if not libero_assets_ready(root):
            download_assets(backend, [])
        if not libero_assets_ready(root):
            raise FileNotFoundError(f"LIBERO asset preparation is incomplete at {root}")
        libero._assets_path_cache = str(root)
        print(f"[assets] LIBERO assets ready: {root}", flush=True)
    elif backend == "maniskill":
        from ..maniskill_backend import prepare_maniskill

        prepare_maniskill()
        required = maniskill_asset_ids(args.task, robots)
        if required:
            download_assets(backend, required)
    elif backend == "robocasa":
        required = ["tex", "fixtures_lw", "objs_lw", "objs_objaverse", "objs_aigen"]
        # Wheels include partial fixture/object directories. Only the downloader's
        # completed-extraction receipt distinguishes them from installed packs.
        download_assets(backend, required)
    else:
        raise ValueError("Unknown asset backend")


if __name__ == "__main__":
    main()
