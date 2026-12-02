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
    if item.get("local_path"):
        import sys

        from ..checkpoint_files import fingerprint_local_checkpoint

        print(
            "[model] Fingerprinting local checkpoint files for reproducible retesting",
            file=sys.stderr,
            flush=True,
        )
        identity["local_file_sha256"] = fingerprint_local_checkpoint(folder)
        if (
            item.get("expected_local_file_sha256") is not None
            and identity["local_file_sha256"] != item["expected_local_file_sha256"]
        ):
            raise ValueError(
                "The original local checkpoint files changed after the source run. Restore its snapshot or rerun it as a new baseline."
            )
    if item.get("architecture") == "ufactory-ddpg":
        from ..ufactory_policy import CHECKPOINT_SHA256

        identity.update(
            source_checkpoint_sha256=CHECKPOINT_SHA256,
            converted_actor_sha256=hashlib.sha256((folder / "actor.npz").read_bytes()).hexdigest(),
        )
    if item.get("architecture") == "diffusion-toolhang-transformer":
        from ..diffusion_toolhang import CHECKPOINT_SHA256, CHECKPOINT_URL, CODE_REVISION

        identity.update(
            source="checksum-pinned publisher checkpoint; converted EMA tensors",
            source_checkpoint_sha256=CHECKPOINT_SHA256,
            source_url=CHECKPOINT_URL,
            code_revision=CODE_REVISION,
        )
    if item.get("architecture") == "sb3-panda-tqc":
        config = json.loads((folder / "config.json").read_text())
        identity.update(
            source="checksum-pinned RL Zoo actor; native Panda-Gym v3 port",
            source_checkpoint_sha256=config["source_sha256"],
            converted_actor_sha256=config["actor_sha256"],
            training_environment=config["training_environment"],
            execution_environment=config["execution_environment"],
        )
    if item.get("architecture") == "pi05":
        from ..paligemma import TOKENIZER_SHA256, TOKENIZER_URL

        identity["tokenizer"] = {"url": TOKENIZER_URL, "sha256": TOKENIZER_SHA256}
    args.output.write_text(
        json.dumps(dict(recipe=item, checkpoint=str(folder), identity=identity), indent=2)
    )


if __name__ == "__main__":
    main()
