"""Published TQC actors retain exact numeric-goal interfaces and native evidence."""

import hashlib
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from robogogogo.workbench.sb3_panda import (
    PROFILES,
    STATE_KEYS,
    action_semantics,
    convert_checkpoint,
    state_names,
    validate_config,
)
from robogogogo.workbench.workflows.graph import task_config, templates, validate_graph
from robogogogo.workbench.workflows.jobs import task_runtime
from robogogogo.workbench.workflows.models import compatible_policy_recipes, recipe

PROBE = Path(__file__).resolve().parents[1] / "runs/integration-expansion-source-review"
NATIVE = os.environ.get("ROBOGOGOGO_TEST_SB3_PANDA") == "1"


def config(task):
    name = "panda-push-policy" if task == "Push" else "panda-pick-place-policy"
    return task_config({"preset": name})


@pytest.mark.parametrize("task", PROFILES)
def test_recipes_bind_numeric_goals_to_one_native_robot_task_and_runtime(task):
    profile = PROFILES[task]
    value = config(task)
    validate_config(value, task)
    assert task_runtime(value) == "sb3-panda"
    assert compatible_policy_recipes(value) == [profile["id"]]
    item = recipe({"recipe": profile["id"]})
    assert item["revision"] == profile["revision"]
    assert item["language_conditioned"] is False
    assert item["published_step_budget"] == 50
    graph = next(t["graph"] for t in templates() if t["id"] == profile["id"])
    validate_graph(graph)
    rollout = next(n for n in graph["nodes"] if n["type"] == "rollout")
    assert rollout["parameters"]["steps"] == 400
    assert (
        len({n for values in state_names(task).values() for n in values})
        == 6 + profile["observation_dim"]
    )
    with pytest.raises(ValueError, match="pinned"):
        recipe({"recipe": profile["id"], "repository": "other/model"})
    with pytest.raises(ValueError, match="pinned"):
        recipe({"recipe": profile["id"], "local_path": "/not/a/curated/actor"})


@pytest.mark.parametrize(
    "change",
    [
        {"robots": ("Sawyer",)},
        {"control_hz": 20},
        {"backend": "robosuite"},
        {"kwargs": {"state_keys": list(reversed(STATE_KEYS))}},
        {"camera_size": (128, 128)},
    ],
)
def test_incompatible_native_contract_fails_before_setup(change):
    with pytest.raises(ValueError, match="requires its Panda"):
        validate_config(replace(config("Push"), **change), "Push")


def test_state_policy_cannot_be_used_on_another_task_or_advertised_as_cuda():
    assert "sb3-panda-push" not in compatible_policy_recipes(config("PickAndPlace"))
    graph = next(t["graph"] for t in templates() if t["id"] == "sb3-panda-push")
    next(n for n in graph["nodes"] if n["type"] == "model")["parameters"]["device"] = "cuda"
    with pytest.raises(ValueError, match="runs on CPU"):
        validate_graph(graph)


def test_unverified_tensor_file_is_rejected_before_deserialization(tmp_path):
    source = tmp_path / "policy.pth"
    source.write_bytes(b"not the publisher's tensor file")
    with pytest.raises(ValueError, match="checksum"):
        convert_checkpoint(source, tmp_path / "converted", "Push")
    assert not (tmp_path / "converted").exists()


@pytest.mark.skipif(
    not NATIVE, reason="Requires the isolated sb3-panda runtime and pinned actor files"
)
@pytest.mark.parametrize("task", PROFILES)
def test_converted_actor_matches_upstream_policy_and_rejects_changed_semantics(task, tmp_path):
    import torch
    from sb3_contrib.tqc.policies import MultiInputPolicy

    from robogogogo.workbench.backends import make_environment
    from robogogogo.workbench.sb3_panda import PandaPolicy

    source = PROBE / task / "policy.pth"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == PROFILES[task]["sha256"]
    converted = convert_checkpoint(source, tmp_path / "actor", task)
    policy = PandaPolicy(converted)
    environment = make_environment(config(task))
    try:
        observation = environment.reset(0)
        policy.reset(environment.spec.to_dict())
        native = environment.env.unwrapped
        # Match the upstream actor on its time-augmented observation space.
        from gymnasium import spaces

        space = spaces.Dict(
            {
                k: spaces.Box(-np.inf, np.inf, (s,), dtype=np.float32)
                for k, s in policy.shapes.items()
            }
        )
        original = MultiInputPolicy(
            space, native.action_space, lambda _: 0.0, net_arch=[512] * 3, use_sde=False
        )
        weights = torch.load(source, weights_only=True, map_location="cpu")
        original.actor.load_state_dict(
            {k.removeprefix("actor."): v for k, v in weights.items() if k.startswith("actor.")},
            strict=True,
        )
        original.set_training_mode(False)
        for _ in range(3):
            parts = {}
            offset = 0
            for key in STATE_KEYS:
                size = policy.shapes[key]
                parts[key] = observation.state[offset : offset + size]
                offset += size
            with torch.inference_mode():
                expected, _ = original.actor.predict(parts, deterministic=True)
            actual = policy.act(
                {"state": observation.state.tolist(), "instruction": "Unrelated text"}
            )
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)
            result = environment.step(np.asarray(actual))
            observation = result.observation
        bad = replace(
            environment.spec,
            action_semantics={**action_semantics(task), "displacement_scale_m": 1.0},
        )
        with pytest.raises(ValueError, match="declared native"):
            policy.reset(bad.to_dict())
        bad = replace(
            environment.spec,
            task_metadata={**environment.spec.task_metadata, "time_feature_horizon": 400},
        )
        with pytest.raises(ValueError, match="declared native"):
            policy.reset(bad.to_dict())
        bad = replace(environment.spec, state_names=tuple(reversed(environment.spec.state_names)))
        with pytest.raises(ValueError, match="declared native"):
            policy.reset(bad.to_dict())
    finally:
        environment.close()


@pytest.mark.skipif(not NATIVE, reason="Requires isolated sb3-panda native physics/rendering")
def test_native_time_wrapper_recording_and_space_are_consistent(tmp_path):
    from robogogogo.workbench.adapter_check import check_environment
    from robogogogo.workbench.episodes import Episode

    report = check_environment(config("Push"), tmp_path / "check", steps=3)
    assert report["status"] == "passed", report
    archive = Episode(tmp_path / "check/episode.zip")
    assert archive.data["state"].shape == (4, 25)
    assert archive.images(0)["scene"].shape == (320, 480, 3)
    np.testing.assert_allclose(archive.data["state"][:, -1], [1.0, 0.98, 0.96, 0.94], atol=1e-7)
    assert archive.spec.runtime_versions["panda-gym"] == "3.0.7"


@pytest.mark.skipif(not NATIVE, reason="Requires isolated native Panda-Gym runtime")
def test_workbench_bridge_preserves_the_raw_native_observation_and_transition():
    import copy

    import gymnasium as gym
    import panda_gym  # noqa: F401
    from sb3_contrib.common.wrappers import TimeFeatureWrapper

    from robogogogo.workbench.backends import make_environment

    raw = gym.make(
        "PandaPush-v3",
        render_mode="rgb_array",
        renderer="Tiny",
        render_width=480,
        render_height=320,
    )
    boundary = gym.Wrapper(raw)
    boundary.observation_space = copy.deepcopy(raw.observation_space)
    reference = TimeFeatureWrapper(boundary)
    adapted = make_environment(config("Push"))
    try:
        direct, _ = reference.reset(seed=5)
        observed = adapted.reset(5)
        for _ in range(4):
            flat = np.concatenate([direct[key] for key in STATE_KEYS])
            np.testing.assert_allclose(observed.state, flat, atol=1e-7, rtol=0)
            action = np.array([0.3, -0.2, -0.5], dtype=np.float32)
            direct, reward, terminated, truncated, info = reference.step(action)
            result = adapted.step(action)
            assert result.reward == reward
            assert result.terminated == terminated and result.truncated == truncated
            assert result.success == bool(info["is_success"])
            observed = result.observation
    finally:
        reference.close()
        adapted.close()


def test_panda_library_pairs_and_native_thumbnails_need_no_runtime(tmp_path):
    from io import BytesIO

    from fastapi.testclient import TestClient
    from PIL import Image

    from robogogogo.workbench.workflows.api import create_app
    from robogogogo.workbench.workflows.recommendations import recommend_templates

    with TestClient(create_app(workspace=tmp_path / "jobs")) as client:
        for scene, recipe_id in (
            ("panda-push-policy", "sb3-panda-push"),
            ("panda-pick-place-policy", "sb3-panda-pick-place"),
        ):
            response = client.get(f"/api/workbench/previews/{scene}")
            assert response.status_code == 200
            assert response.headers["content-type"] == "image/jpeg"
            assert Image.open(BytesIO(response.content)).size == (480, 320)
            options = recommend_templates({"preset": scene})
            assert options["has_native_policy"]
            assert next(x["id"] for x in options["options"] if x["recommended"]) == recipe_id
            assert recipe({"recipe": recipe_id})["status"] == "native-smoke-verified"
    assert not list((tmp_path / "jobs").glob("*/run.log"))
