"""Portable, aligned workbench episodes independent of simulator internals."""

import io
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from .contracts import EnvironmentSpec, Observation

SCHEMA = "robogogogo-workbench-episode-v1"
TRANSITIONS = ("action", "reward", "terminated", "truncated", "success", "success_known")


class EpisodeWriter:
    def __init__(self, directory, spec, initial, *, seed, policy):
        self.directory, self.spec = Path(directory), spec
        self.directory.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix=".episode-", dir=self.directory)
        self.root = Path(self.temp.name)
        self.metadata = dict(
            schema=SCHEMA,
            environment=spec.to_dict(),
            seed=seed,
            policy=policy,
            origin="simulation",
            image_convention="RGB HWC, top-left origin",
        )
        self.frames, self.results, self.diagnostics = [], [], []
        try:
            self._capture(initial)
        except BaseException:
            self.close()
            raise

    def _capture(self, observation):
        observation.validate(self.spec)
        index = len(self.frames)
        expected = index / self.spec.config.control_hz
        if not np.isclose(observation.timestamp, expected, atol=1e-8, rtol=0):
            raise ValueError("Observation timestamps must align with the declared control rate")
        for camera, image in observation.images.items():
            # Camera names are metadata, never used as filesystem path segments.
            camera_index = list(self.spec.camera_shapes).index(camera)
            folder = self.root / "rgb" / str(camera_index)
            folder.mkdir(parents=True, exist_ok=True)
            Image.fromarray(image).save(folder / f"{index:06d}.png")
        self.frames.append((observation.state.copy(), float(observation.timestamp)))

    def append(self, action, result):
        if self.results and (self.results[-1][2] or self.results[-1][3]):
            raise ValueError("Cannot append after an episode has ended")
        action = self.spec.validate_action(action)
        if not np.isfinite(result.reward):
            raise ValueError("Episode reward must be finite")
        if result.success is not None and type(result.success) is not bool:
            raise ValueError("Task success must be boolean or unknown")
        self._capture(result.observation)
        self.diagnostics.append(dict(result.diagnostics))
        self.results.append(
            (
                action,
                float(result.reward),
                bool(result.terminated),
                bool(result.truncated),
                result.success is True,
                result.success is not None,
            )
        )

    def save(self, path, *, end_reason):
        if not self.results:
            raise ValueError("Cannot save an episode without transitions")
        path = Path(path)
        arrays = dict(
            state=np.stack([frame[0] for frame in self.frames]),
            timestamp=np.array([frame[1] for frame in self.frames]),
        )
        for index, key in enumerate(TRANSITIONS):
            arrays[key] = np.array([result[index] for result in self.results])
        metadata = {**self.metadata, "steps": len(self.results), "end_reason": end_reason}
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        # Exclusive creation prevents accidental replacement of previous evidence.
        with path.open("xb") as output:
            try:
                with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                    archive.writestr(
                        "episode.json", json.dumps(metadata, indent=2, allow_nan=False)
                    )
                    archive.writestr("trajectory.npz", buffer.getvalue())
                    if any(self.diagnostics):
                        diagnostics = json.dumps(self.diagnostics, allow_nan=False)
                        if len(diagnostics.encode()) > 32_000_000:
                            raise ValueError("Episode diagnostics exceed the 32 MB budget")
                        archive.writestr("diagnostics.json", diagnostics)
                    for image in sorted((self.root / "rgb").glob("*/*.png")):
                        archive.write(image, image.relative_to(self.root).as_posix())
            except BaseException:
                path.unlink(missing_ok=True)
                raise
        return metadata

    def close(self):
        self.temp.cleanup()


class Episode:
    def __init__(self, path):
        self.path = Path(path)
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Episode contains duplicate archive members")
            if archive.getinfo("episode.json").file_size > 1_000_000:
                raise ValueError("Episode metadata is too large")
            self.manifest = json.loads(archive.read("episode.json"))
            if self.manifest.get("schema") != SCHEMA or self.manifest.get("origin") != "simulation":
                raise ValueError("Not a supported workbench simulation episode")
            self.spec = EnvironmentSpec.from_dict(self.manifest["environment"])
            self.steps = self.manifest["steps"]
            if type(self.steps) is not int or not 1 <= self.steps <= self.spec.config.max_steps:
                raise ValueError("Invalid episode length")
            member = archive.getinfo("trajectory.npz")
            if member.file_size > 128_000_000:
                raise ValueError("Episode trajectory is too large")
            payload = archive.read(member)
            with zipfile.ZipFile(io.BytesIO(payload)) as inner:
                if sum(item.file_size for item in inner.infolist()) > 128_000_000:
                    raise ValueError("Episode arrays are too large")
            with np.load(io.BytesIO(payload), allow_pickle=False) as data:
                self.data = {key: data[key] for key in data.files}
            expected_names = {"episode.json", "trajectory.npz"}
            self.diagnostics = []
            if "diagnostics.json" in names:
                if archive.getinfo("diagnostics.json").file_size > 32_000_000:
                    raise ValueError("Episode diagnostics are too large")
                self.diagnostics = json.loads(archive.read("diagnostics.json"))
                if (
                    not isinstance(self.diagnostics, list)
                    or len(self.diagnostics) != self.steps
                    or any(not isinstance(row, dict) for row in self.diagnostics)
                ):
                    raise ValueError("Episode diagnostics must align with transitions")
                expected_names.add("diagnostics.json")
            for index, shape in enumerate(self.spec.camera_shapes.values()):
                if len(shape) != 3 or shape[2] != 3:
                    raise ValueError("Invalid RGB camera shape")
                for frame in range(self.steps + 1):
                    name = f"rgb/{index}/{frame:06d}.png"
                    member = archive.getinfo(name)
                    if member.file_size > 16_000_000:
                        raise ValueError("Episode image is too large")
                    with Image.open(io.BytesIO(archive.read(member))) as image:
                        if image.mode != "RGB" or image.size != (shape[1], shape[0]):
                            raise ValueError("Image dimensions do not match the episode camera")
                        image.verify()
                    expected_names.add(name)
            if set(names) != expected_names:
                raise ValueError("Episode archive has unexpected members")
        shapes = {
            "state": (self.steps + 1, len(self.spec.state_names)),
            "timestamp": (self.steps + 1,),
            "action": (self.steps, len(self.spec.action_names)),
            **{key: (self.steps,) for key in TRANSITIONS if key != "action"},
        }
        if self.data.keys() != shapes.keys():
            raise ValueError("Episode fields do not match the schema")
        for key, shape in shapes.items():
            if self.data[key].shape != shape or not np.isfinite(self.data[key]).all():
                raise ValueError(f"Unaligned or nonfinite episode field: {key}")
        for key in ("terminated", "truncated", "success", "success_known"):
            if self.data[key].dtype != np.bool_:
                raise ValueError(f"Episode {key} must be boolean")
        if np.any(self.data["success"] & ~self.data["success_known"]):
            raise ValueError("An unknown outcome cannot be labeled successful")
        if np.any(self.data["terminated"][:-1] | self.data["truncated"][:-1]):
            raise ValueError("Episode includes actions after a terminal transition")
        expected_time = np.arange(self.steps + 1) / self.spec.config.control_hz
        if not np.allclose(self.data["timestamp"], expected_time, atol=1e-8, rtol=0):
            raise ValueError("Episode timestamps are not aligned")
        for action in self.data["action"]:
            self.spec.validate_action(action)

    def images(self, frame):
        if type(frame) is not int or not 0 <= frame <= self.steps:
            raise ValueError("Frame index is outside this episode")
        with zipfile.ZipFile(self.path) as archive:
            return {
                camera: np.array(Image.open(io.BytesIO(archive.read(f"rgb/{i}/{frame:06d}.png"))))
                for i, camera in enumerate(self.spec.camera_shapes)
            }

    def observation(self, frame):
        return Observation(
            self.data["state"][frame].copy(),
            self.images(frame),
            float(self.data["timestamp"][frame]),
        )

    def summary(self):
        known = bool(self.data["success_known"][-1])
        return dict(
            backend=self.spec.config.backend,
            task=self.spec.config.task,
            robots=list(self.spec.config.robots),
            steps=self.steps,
            duration=self.steps / self.spec.config.control_hz,
            total_reward=float(self.data["reward"].sum()),
            success=bool(self.data["success"][-1]) if known else None,
            terminated=bool(self.data["terminated"][-1]),
            truncated=bool(self.data["truncated"][-1]),
            cameras=list(self.spec.camera_shapes),
            state_dimensions=len(self.spec.state_names),
            action_dimensions=len(self.spec.action_names),
        )
