"""Asset preparation in the native runtime, avoiding imports in the UI process."""

import argparse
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
        from ..libero_backend import prepare_libero

        libero = prepare_libero()
        root = Path(libero.get_libero_path("assets"))
        if not all(
            (root / name).is_dir()
            for name in ("scenes", "stable_hope_objects", "articulated_objects")
        ):
            download_assets(backend, [])
    elif backend == "maniskill":
        from ..maniskill_backend import prepare_maniskill

        prepare_maniskill()
        required = maniskill_asset_ids(args.task, robots)
        if required:
            download_assets(backend, required)
    elif backend == "robocasa":
        from robocasa.scripts.download_kitchen_assets import DOWNLOAD_ASSET_REGISTRY

        required = ["tex", "fixtures_lw", "objs_lw", "objs_objaverse", "objs_aigen"]
        missing = [
            name for name in required if not Path(DOWNLOAD_ASSET_REGISTRY[name]["folder"]).is_dir()
        ]
        if missing:
            download_assets(backend, missing)
    else:
        raise ValueError("Unknown asset backend")


if __name__ == "__main__":
    main()
