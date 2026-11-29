"""Asset preparation in the native runtime, avoiding imports in the UI process."""

import sys
from pathlib import Path

from ..assets import download_assets


def main():
    backend, *robots = sys.argv[1:]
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
        download_assets(backend, robots)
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
