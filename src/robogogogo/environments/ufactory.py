"""Pinned UFACTORY xArm6 Reach environment; numeric goals, not language goals."""

import hashlib
import io
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

import gymnasium as gym

REVISION = "5d93e0419193bfed8a7cefc7bbe9b045a650f049"
SOURCE_SHA256 = "77e14f3c53a52a7a4d0a92a909f3ed7b0e8ab6ec4664fe906ac58d27b230eb42"
SOURCE_URL = f"https://codeload.github.com/xArm-Developer/uf-gym/zip/{REVISION}"
ENV_ID = "RoboGoGoGoXArm6Reach-v0"


def source_directory():
    root = Path(os.environ.get("ROBOGOGOGO_ASSET_DIR", Path.home() / ".cache/robogogogo/assets"))
    target = root / "ufactory" / REVISION
    receipt = target / "source.json"
    if receipt.is_file() and json.loads(receipt.read_text()).get("sha256") == SOURCE_SHA256:
        return target / f"uf-gym-{REVISION}"
    print("Preparing pinned UFACTORY simulator assets", file=sys.stderr, flush=True)
    with urllib.request.urlopen(SOURCE_URL, timeout=120) as response:
        data = response.read(50_000_001)
    if len(data) > 50_000_000 or hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError("UFACTORY source archive checksum mismatch")
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for entry in archive.infolist():
            path = target / entry.filename
            if not path.resolve().is_relative_to(target.resolve()):
                raise ValueError("Invalid UFACTORY source archive path")
        archive.extractall(target)
    receipt.write_text(json.dumps(dict(url=SOURCE_URL, revision=REVISION, sha256=SOURCE_SHA256)))
    return target / f"uf-gym-{REVISION}"


class XArm6Reach(gym.Wrapper):
    def __init__(self, render_mode="rgb_array", render_width=240, render_height=144):
        from importlib.metadata import version

        source = source_directory()
        sys.path.insert(0, str(source))
        try:
            from uf_gym.envs.uf_tasks.xarm6_tasks import XArm6ReachEnv
        finally:
            sys.path.remove(str(source))
        native = XArm6ReachEnv(
            render_mode=render_mode,
            renderer="Tiny",
            render_width=render_width,
            render_height=render_height,
            control_type="ee",
        )
        super().__init__(native)
        self.dt = native.sim.dt
        self.workbench_spec = dict(
            action_names=["eef_delta_x", "eef_delta_y", "eef_delta_z"],
            action_semantics=dict(
                mode="eef_delta_position",
                units="normalized",
                frame="world",
                displacement_scale_m=0.05,
                orientation="fixed [1,0,0,0]",
                controller="UFACTORY inverse kinematics",
                gripper="blocked",
            ),
            observation_names={
                "achieved_goal": [f"eef_position_{x}" for x in "xyz"],
                "desired_goal": [f"target_position_{x}" for x in "xyz"],
                "observation": [f"robot_eef_position_{x}" for x in "xyz"]
                + [f"robot_eef_velocity_{x}" for x in "xyz"],
            },
            task_metadata=dict(
                instruction="Reach the sampled numeric target with the xArm6 end effector.",
                goal_type="numeric_position",
                source_revision=REVISION,
                source_sha256=SOURCE_SHA256,
                success="native Reach.is_success; distance < 0.05 m",
            ),
            runtime_versions={
                "pybullet": version("pybullet"),
                "panda-gym": version("panda-gym"),
                "uf-gym": REVISION,
            },
        )
        # Gym's unwrapped property normally resolves through this wrapper.
        native.workbench_spec = self.workbench_spec
        native.dt = self.dt


gym.register(ENV_ID, entry_point=XArm6Reach, max_episode_steps=None)
