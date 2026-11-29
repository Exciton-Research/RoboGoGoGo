"""Export validated, compatible episodes through the official LeRobot SDK."""

import hashlib
import importlib.metadata
import json
import re
import tempfile
from pathlib import Path

import numpy as np

from .episodes import Episode
from .policies import recorded_instruction, transition_instruction


def dataset_contract(spec):
    """Task names may differ; robot, sensors, rate, and control meaning may not."""
    return dict(
        backend=spec.config.backend,
        backend_version=spec.backend_version,
        robots=list(spec.config.robots),
        control_hz=spec.config.control_hz,
        state_names=list(spec.state_names),
        action_names=list(spec.action_names),
        action_low=list(spec.action_low),
        action_high=list(spec.action_high),
        action_semantics=spec.action_semantics,
        camera_shapes={k: list(v) for k, v in spec.camera_shapes.items()},
    )


def export_dataset(paths, output, *, repo_id="local/robogogogo", videos=False):
    paths = [Path(p) for p in paths]
    if not paths or len(set(p.resolve() for p in paths)) != len(paths):
        raise ValueError("Provide distinct episode archives")
    if len(repo_id.split("/")) != 2 or not all(
        re.fullmatch(r"[\w.-]+", p) for p in repo_id.split("/")
    ):
        raise ValueError("Dataset ID must have the form owner/dataset")
    episodes = [Episode(path) for path in paths]
    spec = episodes[0].spec
    contract = dataset_contract(spec)
    if any(dataset_contract(e.spec) != contract for e in episodes[1:]):
        raise ValueError(
            "Export each distinct robot, action contract, camera layout, and control rate separately"
        )
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    output = Path(output)
    if output.exists():
        raise FileExistsError("Dataset destination exists; choose a new directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    features = {
        "observation.state": dict(
            dtype="float32", shape=(len(spec.state_names),), names=list(spec.state_names)
        ),
        "action": dict(
            dtype="float32", shape=(len(spec.action_names),), names=list(spec.action_names)
        ),
        "next.observation.state": dict(
            dtype="float32", shape=(len(spec.state_names),), names=list(spec.state_names)
        ),
        "next.reward": dict(dtype="float32", shape=(1,), names=None),
        "next.done": dict(dtype="bool", shape=(1,), names=None),
        "next.terminated": dict(dtype="bool", shape=(1,), names=None),
        "next.truncated": dict(dtype="bool", shape=(1,), names=None),
        "next.success": dict(dtype="bool", shape=(1,), names=None),
        "next.success_known": dict(dtype="bool", shape=(1,), names=None),
    }
    camera_keys = {}
    for index, (name, shape) in enumerate(spec.camera_shapes.items()):
        # Canonical keys avoid unsafe names and retain the original mapping below.
        key = f"camera_{index}"
        camera_keys[name] = key
        for prefix in ("observation.images", "next.images"):
            features[f"{prefix}.{key}"] = dict(
                dtype="video" if videos else "image",
                shape=(3, shape[0], shape[1]),
                names=["channels", "height", "width"],
            )
    with tempfile.TemporaryDirectory(prefix=".lerobot-export-", dir=output.parent) as tmp:
        root = Path(tmp) / "dataset"
        dataset = LeRobotDataset.create(
            repo_id=repo_id,
            root=root,
            fps=spec.config.control_hz,
            robot_type="+".join(spec.config.robots) or spec.config.task,
            features=features,
            use_videos=videos,
        )
        sources = []
        try:
            for episode in episodes:
                data = episode.data
                images = episode.images(0)
                for index in range(episode.steps):
                    next_images = episode.images(index + 1)
                    frame = {
                        "observation.state": data["state"][index].astype(np.float32),
                        "action": data["action"][index].astype(np.float32),
                        "next.observation.state": data["state"][index + 1].astype(np.float32),
                        "next.reward": np.array([data["reward"][index]], np.float32),
                        "next.done": np.array(
                            [data["terminated"][index] or data["truncated"][index]], bool
                        ),
                        "task": transition_instruction(episode, index),
                    }
                    for name in ("terminated", "truncated", "success", "success_known"):
                        frame[f"next.{name}"] = np.array([data[name][index]], bool)
                    for camera, key in camera_keys.items():
                        frame[f"observation.images.{key}"] = images[camera]
                        frame[f"next.images.{key}"] = next_images[camera]
                    dataset.add_frame(frame)
                    images = next_images
                dataset.save_episode()
                with episode.path.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                sources.append(
                    dict(
                        archive=episode.path.name,
                        sha256=digest,
                        seed=episode.manifest["seed"],
                        policy=episode.manifest["policy"],
                        task=episode.spec.config.to_dict(),
                        summary=episode.summary(),
                        runtime_versions=episode.spec.runtime_versions,
                        task_metadata=episode.spec.task_metadata,
                        policy_instruction=recorded_instruction(episode),
                        success_scope="native simulator task",
                    )
                )
        finally:
            dataset.finalize()
        provenance = dict(
            schema="robogogogo-lerobot-export-v1",
            lerobot_version=importlib.metadata.version("lerobot"),
            dataset_contract=contract,
            camera_keys=camera_keys,
            sources=sources,
            alignment="Row t contains observation[t], action[t], reward[t], terminal flags[t], "
            "and next observation/images[t+1]. Native archives retain T+1 observations.",
            publication="Local export only; nothing is uploaded to the Hugging Face Hub.",
        )
        (root / "robogogogo.json").write_text(
            json.dumps(provenance, indent=2, allow_nan=False) + "\n"
        )
        if output.exists():
            raise FileExistsError("Dataset destination was created during export")
        root.rename(output)
    return dict(
        root=str(output),
        episodes=len(episodes),
        frames=sum(e.steps for e in episodes),
        cameras=list(camera_keys),
        uploaded=False,
    )
