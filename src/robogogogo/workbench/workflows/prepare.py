"""Asset preparation in the native runtime, avoiding imports in the UI process."""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from importlib import metadata
from pathlib import Path

from ..assets import download_assets


def maniskill_asset_ids(task, robots):
    from mani_skill.utils.registration import REGISTERED_ENVS

    if task and task not in REGISTERED_ENVS:
        raise ValueError(f"Unknown ManiSkill task: {task}")
    return list(
        dict.fromkeys([*robots, *(REGISTERED_ENVS[task].asset_download_ids if task else [])])
    )


def preparation_cache(backend, robots, task):
    """A prior successful native check can avoid reimporting the simulator."""
    root = os.environ.get("ROBOGOGOGO_ASSET_DIR")
    if not root or backend not in ("maniskill", "robocasa"):
        return None
    try:
        version = metadata.version("mani-skill" if backend == "maniskill" else "robocasa")
    except metadata.PackageNotFoundError:
        return None
    request = {
        "backend": backend,
        "version": version,
        "runtime": sys.prefix,
        "robots": robots if backend == "maniskill" else [],
        "task": task if backend == "maniskill" else None,
        "asset_root": os.environ.get("MS_ASSET_DIR") if backend == "maniskill" else None,
    }
    identity = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    return Path(root) / "preparation-receipts" / f"{identity}.json"


def watched_asset(path):
    path = Path(path)
    stat = path.stat()
    if path.is_dir() and not any(path.iterdir()):
        raise ValueError("Empty asset directory")
    return {"path": str(path), "mtime_ns": stat.st_mtime_ns, "size": stat.st_size}


def reuse_preparation(path):
    if path is None:
        return False
    try:
        value = json.loads(path.read_text())
        return value.get("schema") == "robogogogo-asset-preparation-v1" and all(
            watched_asset(row["path"]) == row for row in value["watched"]
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def remember_preparation(path, result):
    if path is None or not isinstance(result, dict) or "paths" not in result:
        return
    watched = [watched_asset(p) for p in result["paths"] + result.get("receipts", [])]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump({"schema": "robogogogo-asset-preparation-v1", "watched": watched}, stream)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["libero", "maniskill", "robocasa"])
    parser.add_argument("robots", nargs="*")
    parser.add_argument("--task")
    args = parser.parse_args()
    backend, robots = args.backend, args.robots
    cache = preparation_cache(backend, robots, args.task)
    if reuse_preparation(cache):
        print(
            f"[assets] Reusing verified {backend} assets; native runtime import skipped.",
            flush=True,
        )
        return
    result = None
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
            result = download_assets(backend, required)
    elif backend == "robocasa":
        required = ["tex", "fixtures_lw", "objs_lw", "objs_objaverse", "objs_aigen"]
        # Wheels include partial fixture/object directories. Only the downloader's
        # completed-extraction receipt distinguishes them from installed packs.
        result = download_assets(backend, required)
    else:
        raise ValueError("Unknown asset backend")
    remember_preparation(cache, result)


if __name__ == "__main__":
    main()
