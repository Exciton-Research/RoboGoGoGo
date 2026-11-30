"""Offline run inspection with synchronized state/action data and camera samples."""

import base64
import io
import json
from importlib.resources import files
from pathlib import Path

import numpy as np
from PIL import Image

from .diagnostics import analyze_episode
from .episodes import Episode
from .evaluation import evaluation_scope
from .policies import recorded_instruction


def create_report(directory, output, *, camera_samples=120):
    directory, output = Path(directory), Path(output)
    if type(camera_samples) is not int or not 1 <= camera_samples <= 1000:
        raise ValueError("Camera sample count must be between 1 and 1000")
    summary = json.loads((directory / "summary.json").read_text())
    episodes = []
    for result in summary["episodes"]:
        value = dict(result=result)
        if result.get("episode"):
            name = result["episode"]
            if Path(name).name != name:
                raise ValueError("Run summary references an episode outside its directory")
            episode = Episode(directory / name)
            indices = np.unique(
                np.linspace(0, episode.steps, min(episode.steps + 1, camera_samples), dtype=int)
            )
            samples = []
            for index in indices:
                images = {}
                for camera, image in episode.images(int(index)).items():
                    buffer = io.BytesIO()
                    Image.fromarray(image).save(buffer, format="PNG")
                    images[camera] = (
                        "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
                    )
                samples.append(dict(index=int(index), images=images))
            value.update(
                diagnostics=analyze_episode(episode),
                instruction=recorded_instruction(episode),
                evaluation_scope=evaluation_scope(
                    policy=episode.manifest.get("policy", {}).get("name"),
                    runtime=episode.manifest.get("policy", {}).get("runtime"),
                    instruction=recorded_instruction(episode),
                    native_instruction=episode.spec.config.instruction,
                ),
                native_instruction=episode.spec.config.instruction,
                metadata=episode.manifest,
                states=episode.data["state"].tolist(),
                actions=episode.data["action"].tolist(),
                state_names=list(episode.spec.state_names),
                samples=samples,
                hz=episode.spec.config.control_hz,
            )
        episodes.append(value)
    encoded = json.dumps(dict(summary=summary, episodes=episodes), allow_nan=False).replace(
        "<", "\\u003c"
    )
    template = files("robogogogo.workbench").joinpath("report.html").read_text()
    with output.open("x") as stream:
        stream.write(template.replace("__DATA__", encoded))
    return dict(report=str(output), episodes=len(episodes), camera_sample_limit=camera_samples)
