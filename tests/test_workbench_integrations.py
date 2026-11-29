"""Contract checks and opt-in native tests for the benchmark integrations."""

import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from robogogogo.workbench.backends import make_environment
from robogogogo.workbench.contracts import TaskConfig
from robogogogo.workbench.episodes import Episode, EpisodeWriter

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "workbench"


def config(name):
    return TaskConfig.from_dict(json.loads((EXAMPLES / f"{name}.json").read_text()))


@pytest.mark.parametrize(
    "module,cls,name,key",
    [
        ("libero_backend", "LiberoEnvironment", "libero-spatial", "control_freq"),
        ("maniskill_backend", "ManiSkillEnvironment", "maniskill-pick-cube", "num_envs"),
        ("robocasa_backend", "RoboCasaEnvironment", "robocasa-open-cabinet", "horizon"),
    ],
)
def test_backend_managed_fields_cannot_be_overridden(module, cls, name, key):
    from importlib import import_module

    environment = getattr(import_module(f"robogogogo.workbench.{module}"), cls)
    value = config(name)
    with pytest.raises(ValueError, match="contract"):
        environment(replace(value, kwargs={**value.kwargs, key: 2}))


@pytest.mark.parametrize(
    "backend,name",
    [
        ("libero", "libero-spatial"),
        ("maniskill", "maniskill-pick-cube"),
        ("maniskill", "maniskill-pick-cube-xarm"),
        ("robocasa", "robocasa-open-cabinet"),
    ],
)
def test_native_reset_rgb_action_and_portable_recording(backend, name, tmp_path):
    if os.environ.get("ROBOGOGOGO_TEST_BACKEND") != backend:
        pytest.skip(f"Set ROBOGOGOGO_TEST_BACKEND={backend} with native assets installed")
    value = replace(config(name), max_steps=2, camera_size=(48, 64))
    if backend == "libero":
        value = replace(
            value, instruction="This placeholder must be replaced by native task language."
        )
    env = make_environment(value)
    writer = None
    try:
        first = env.reset(0)
        second = env.reset(0)
        np.testing.assert_allclose(first.state, second.state, atol=1e-6, rtol=0)
        for camera in value.cameras:
            np.testing.assert_array_equal(first.images[camera], second.images[camera])
            assert first.images[camera].shape == (48, 64, 3)
            assert np.ptp(first.images[camera]) > 0
        assert env.spec.action_semantics
        # State names must refer only to robot proprioception, not object/goal extras.
        assert all(name.startswith(("agent.", "robot")) for name in env.spec.state_names)
        if backend == "libero":
            assert env.spec.config.instruction != value.instruction
            assert env.spec.task_metadata["initial_state_index"] == 0
        writer = EpisodeWriter(tmp_path, env.spec, second, seed=0, policy="integration-check")
        action = np.clip(
            np.zeros(len(env.spec.action_names)), env.spec.action_low, env.spec.action_high
        )
        for i in range(2):
            result = env.step(action)
            assert result.observation.timestamp == (i + 1) / value.control_hz
            assert type(result.success) is bool
            writer.append(action, result)
            if result.terminated or result.truncated:
                break
        assert result.terminated or result.truncated
        archive = tmp_path / "episode.zip"
        writer.save(archive, end_reason="integration-check")
        episode = Episode(archive)
        np.testing.assert_array_equal(episode.data["state"][0], second.state)
        assert episode.data["state"].shape[0] == episode.steps + 1
        for camera in value.cameras:
            np.testing.assert_array_equal(episode.images(0)[camera], second.images[camera])
        with pytest.raises(RuntimeError, match="Reset"):
            env.step(action)
    finally:
        if writer:
            writer.close()
        env.close()


def test_native_harness_websocket_trials_record_separate_seeds(tmp_path):
    if not os.environ.get("ROBOGOGOGO_TEST_HARNESS"):
        pytest.skip("Set ROBOGOGOGO_TEST_HARNESS=1 with vla-eval and robosuite installed")
    from vla_eval.api import evaluate

    from robogogogo.workbench.harness import WorkbenchBenchmark, WorkbenchPolicyServer

    value = replace(config("lift-ur5e"), max_steps=2, camera_size=(32, 40))
    benchmark = WorkbenchBenchmark(value.to_dict())
    try:
        spec = benchmark._ensure_spec()
    finally:
        benchmark.cleanup()
    result = evaluate(
        WorkbenchPolicyServer(spec),
        dict(
            render="gpu",
            output_dir=str(tmp_path / "harness"),
            benchmarks=[
                dict(
                    benchmark="robogogogo.workbench.harness:WorkbenchBenchmark",
                    mode="sync",
                    paced=False,
                    episodes_per_task=2,
                    params=dict(config=value.to_dict(), recordings_dir=str(tmp_path / "episodes")),
                )
            ],
        ),
        docker=False,
    )
    assert result[0]["num_errors"] == 0
    assert result[0]["num_episodes_total"] == 2
    episodes = [Episode(path) for path in (tmp_path / "episodes").glob("*.zip")]
    assert len(episodes) == 2
    assert sorted(episode.manifest["seed"] for episode in episodes) == [0, 1]
    assert all(episode.steps == 2 for episode in episodes)
    assert all(episode.data["timestamp"][-1] == 0.1 for episode in episodes)


def _asset_registry(monkeypatch, tmp_path, members):
    import sys
    import types
    import zipfile

    source = tmp_path / "source.zip"
    with zipfile.ZipFile(source, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    module = types.ModuleType("robocasa.scripts.download_kitchen_assets")
    module.DOWNLOAD_ASSET_REGISTRY = {
        "test": dict(url=source.as_uri(), folder=str(tmp_path / "installed" / "textures"))
    }
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return source


def test_asset_download_records_checksum_and_preserves_completed_install(monkeypatch, tmp_path):
    import hashlib

    from robogogogo.workbench.assets import download_assets

    source = _asset_registry(monkeypatch, tmp_path, {"textures/test.txt": "native texture"})
    expected = hashlib.sha256(source.read_bytes()).hexdigest()
    download_assets("robocasa", ["test"])
    receipt = json.loads((tmp_path / "installed" / ".robogogogo-test-downloaded").read_text())
    assert receipt["sha256"] == expected
    source.unlink()
    download_assets("robocasa", ["test"])
    assert (tmp_path / "installed" / "textures" / "test.txt").read_text() == "native texture"


def test_asset_download_rejects_escape_without_success_receipt(monkeypatch, tmp_path):
    from robogogogo.workbench.assets import download_assets

    _asset_registry(monkeypatch, tmp_path, {"../escape.txt": "invalid"})
    with pytest.raises(ValueError, match="invalid member path"):
        download_assets("robocasa", ["test"])
    assert not (tmp_path / "escape.txt").exists()
    assert not (tmp_path / "installed" / ".robogogogo-test-downloaded").exists()
