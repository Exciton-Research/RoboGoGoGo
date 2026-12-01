"""Explicit, noninteractive downloads into backend-local asset directories."""

import hashlib
import json
import os
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path


def download_assets(backend, names):
    if backend == "libero":
        from huggingface_hub import HfApi, snapshot_download

        from .libero_backend import prepare_libero

        prepare_libero()
        root = Path(os.environ["ROBOGOGOGO_LIBERO_ASSETS"])
        revision = HfApi().repo_info("lerobot/libero-assets", repo_type="dataset").sha
        snapshot_download(
            "lerobot/libero-assets", repo_type="dataset", revision=revision, local_dir=root
        )
        return dict(
            backend=backend,
            repository="lerobot/libero-assets",
            revision=revision,
            directory=str(root.resolve()),
        )
    if backend == "maniskill":
        from .maniskill_backend import prepare_maniskill

        prepare_maniskill()
        from mani_skill.utils import assets
        from mani_skill.utils.download_asset import download

        if not names:
            raise ValueError("Select ManiSkill asset groups with --asset (e.g. xarm6_robotiq)")
        uids = []
        for name in names:
            uids.extend(
                assets.expand_data_group_into_individual_data_source_ids(name)
                if name in assets.DATA_GROUPS
                else [name]
            )
        paths = []
        for uid in dict.fromkeys(uids):
            source = assets.DATA_SOURCES[uid]
            path = Path(source.output_dir) / (source.target_path or source.url.split("/")[-1])
            # Upstream download(non_interactive=True) removes existing assets. Keep
            # completed installations intact; users can remove one explicitly to retry.
            if not path.exists():
                download(source, non_interactive=True)
            if not path.exists():
                raise OSError(f"Asset download did not produce {uid}")
            paths.append(str(path.resolve()))
        return dict(backend=backend, assets=list(dict.fromkeys(uids)), paths=paths)
    if backend == "robocasa":
        from robocasa.scripts.download_kitchen_assets import DOWNLOAD_ASSET_REGISTRY

        names = names or ["tex", "fixtures_lw", "objs_lw", "objs_objaverse", "objs_aigen"]
        for name in names:
            entry = DOWNLOAD_ASSET_REGISTRY[name]
            folder = Path(entry["folder"])
            receipt = folder.parent / f".robogogogo-{name}-downloaded"
            if not receipt.exists() or not folder.is_dir() or not any(folder.iterdir()):
                print(f"[assets] Downloading RoboCasa {name}", file=sys.stderr, flush=True)
                folder.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix=".download-", dir=folder.parent) as temp:
                    archive = Path(temp) / "assets.zip"
                    digest = hashlib.sha256()
                    downloaded, last_progress = 0, time.monotonic()
                    with (
                        urllib.request.urlopen(entry["url"], timeout=120) as source,
                        archive.open("wb") as target,
                    ):
                        while block := source.read(1024 * 1024):
                            target.write(block)
                            digest.update(block)
                            downloaded += len(block)
                            if time.monotonic() - last_progress >= 2:
                                print(
                                    f"[assets] {name}: {downloaded / 1024**2:.0f} MiB downloaded",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                last_progress = time.monotonic()
                    print(
                        f"[assets] Extracting {name} ({downloaded / 1024**2:.0f} MiB)",
                        file=sys.stderr,
                        flush=True,
                    )
                    with zipfile.ZipFile(archive) as package:
                        base = folder.parent.resolve()
                        members = package.infolist()
                        for member in members:
                            if not (base / member.filename).resolve().is_relative_to(base):
                                raise ValueError("Asset archive contains an invalid member path")
                        # Extraction validates each member's CRC; failures propagate.
                        last_progress = time.monotonic()
                        for index, member in enumerate(members, 1):
                            package.extract(member, folder.parent)
                            if time.monotonic() - last_progress >= 2:
                                print(
                                    f"[assets] {name}: extracted {index}/{len(members)} entries",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                last_progress = time.monotonic()
                    if not folder.is_dir() or not any(folder.iterdir()):
                        raise OSError(f"RoboCasa asset archive did not produce {name}")
                    receipt.write_text(
                        json.dumps(dict(url=entry["url"], sha256=digest.hexdigest())) + "\n"
                    )
                print(f"[assets] {name} ready", file=sys.stderr, flush=True)
        return dict(
            backend=backend,
            assets=names,
            paths=[str(Path(DOWNLOAD_ASSET_REGISTRY[name]["folder"]).resolve()) for name in names],
            receipts=[
                str(
                    Path(DOWNLOAD_ASSET_REGISTRY[name]["folder"]).parent
                    / f".robogogogo-{name}-downloaded"
                )
                for name in names
            ],
        )
    raise ValueError(f"Unknown asset backend: {backend}")
