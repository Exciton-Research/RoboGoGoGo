"""Resolve and cache one reviewed VLA model recipe."""

import argparse
import json
from pathlib import Path

from .model_progress import checkpoint_progress
from .models import download, recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    item = recipe(json.loads(args.parameters.read_text()))
    if not item.get("local_path") and item.get("curated") is False:
        from huggingface_hub import HfApi

        item["revision"] = HfApi().model_info(item["repository"], revision=item["revision"]).sha
    directory = args.cache / item["id"] / (item["revision"] or "local")
    progress_directory = (
        Path(item["local_path"]).expanduser() if item.get("local_path") else directory
    )
    with checkpoint_progress(
        progress_directory,
        args.output.with_suffix(".progress.json"),
        approximate_bytes=int(item["approximate_download_gb"] * 1_000_000_000)
        if item.get("curated", True) and not item.get("local_path")
        else None,
    ):
        folder = download(item, directory)
    import hashlib

    identity = dict(
        config_sha256=hashlib.sha256((folder / "config.json").read_bytes()).hexdigest(),
        weight_files=[
            dict(name=p.name, bytes=p.stat().st_size)
            for p in sorted([*folder.glob("*.safetensors"), *folder.glob("*.npz")])
        ],
        source="local files; not a verified Hub revision"
        if item.get("local_path")
        else "pinned Hugging Face snapshot",
    )
    if item.get("architecture") == "ufactory-ddpg":
        from ..ufactory_policy import CHECKPOINT_SHA256

        identity.update(
            source_checkpoint_sha256=CHECKPOINT_SHA256,
            converted_actor_sha256=hashlib.sha256((folder / "actor.npz").read_bytes()).hexdigest(),
        )
    if item.get("architecture") == "pi05":
        from ..paligemma import TOKENIZER_SHA256, TOKENIZER_URL

        identity["tokenizer"] = {"url": TOKENIZER_URL, "sha256": TOKENIZER_SHA256}
    args.output.write_text(
        json.dumps(dict(recipe=item, checkpoint=str(folder), identity=identity), indent=2)
    )


if __name__ == "__main__":
    main()
