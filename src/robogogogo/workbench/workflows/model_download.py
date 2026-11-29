"""Resolve and cache one reviewed VLA model recipe."""

import argparse
import json
from pathlib import Path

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
    folder = download(item, args.cache / item["id"] / (item["revision"] or "local"))
    import hashlib

    identity = dict(
        config_sha256=hashlib.sha256((folder / "config.json").read_bytes()).hexdigest(),
        weight_files=[
            dict(name=p.name, bytes=p.stat().st_size) for p in sorted(folder.glob("*.safetensors"))
        ],
        source="local files; not a verified Hub revision"
        if item.get("local_path")
        else "pinned Hugging Face snapshot",
    )
    if item.get("architecture") == "pi05":
        from ..paligemma import TOKENIZER_SHA256, TOKENIZER_URL

        identity["tokenizer"] = {"url": TOKENIZER_URL, "sha256": TOKENIZER_SHA256}
    args.output.write_text(
        json.dumps(dict(recipe=item, checkpoint=str(folder), identity=identity), indent=2)
    )


if __name__ == "__main__":
    main()
