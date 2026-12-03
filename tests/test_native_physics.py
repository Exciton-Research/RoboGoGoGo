"""Opt-in native tests for physical conditions, observations and recording semantics."""

import copy
import json
import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("ROBOGOGOGO_PHYSICS_NATIVE") != "1",
    reason="Requires qualified native physics runtime",
)


def config():
    from robogogogo.workbench.workflows.graph import presets

    value = copy.deepcopy(next(p["config"] for p in presets() if p["id"] == "kinova-groceries"))
    value["cameras"] = []
    value["kwargs"].update(state_mode="object", reset_mode="reuse", reward_shaping=True)
    return value


def test_nominal_physical_diagnostics_preserve_original_native_motion_and_reward():
    from robogogogo.workbench.contracts import TaskConfig
    from robogogogo.workbench.robosuite_backend import RobosuiteEnvironment

    original = config()
    explicit = copy.deepcopy(original)
    explicit["kwargs"]["physics"] = {"observations": False}
    old, new = [RobosuiteEnvironment(TaskConfig.from_dict(c)) for c in (original, explicit)]
    try:
        np.testing.assert_allclose(old.reset(123).state, new.reset(123).state, rtol=0, atol=1e-7)
        for _ in range(4):
            action = np.zeros(len(old.spec.action_names))
            a, b = old.step(action), new.step(action)
            np.testing.assert_allclose(a.observation.state, b.observation.state, rtol=0, atol=1e-6)
            assert a.reward == pytest.approx(b.reward, abs=1e-8)
            assert a.success == b.success
    finally:
        old.close()
        new.close()


def test_physical_features_have_units_without_exposing_mass_and_friction_to_policy():
    from robogogogo.workbench.online_environment import OnlineEnvironment

    value = config()
    value["kwargs"]["physics"] = {
        "observations": True,
        "mass_scale": [0.5, 2],
        "friction_scale": [0.5, 1.5],
    }
    env = OnlineEnvironment(value)
    try:
        first, info = env.reset(seed=123)
        parameters = copy.deepcopy(info["physics"]["parameters"])
        names = env.specification.state_names
        assert (
            len(first) == len(names) and len([n for n in names if n.startswith("physics.")]) == 72
        )
        assert not any("mass" in name or "friction" in name for name in names)
        physics = env.native.physics
        for obj, ids in zip(physics.objects, physics.groups):
            factor = parameters["mass_scales"][obj.name]
            np.testing.assert_allclose(physics.model.body_mass[ids], physics.mass0[ids] * factor)
            np.testing.assert_allclose(
                physics.model.body_inertia[ids], physics.inertia0[ids] * factor
            )
        np.testing.assert_allclose(
            physics.model.geom_friction[:, 0],
            physics.friction0[:, 0] * parameters["sliding_friction_scale"],
        )
        env.step(np.zeros(env.action_space.shape))
        repeated, again = env.reset(seed=123)
        np.testing.assert_array_equal(first, repeated)
        assert parameters == again["physics"]["parameters"]
        assert all(row["unit"] for row in env.specification.task_metadata["physics"]["features"])
    finally:
        env.close()


def test_physical_recording_diagnostics_align_with_control_steps(tmp_path):
    from robogogogo.workbench.contracts import TaskConfig
    from robogogogo.workbench.episodes import Episode, EpisodeWriter
    from robogogogo.workbench.robosuite_backend import RobosuiteEnvironment

    value = config()
    value["max_steps"] = 8
    value["kwargs"]["physics"] = {"observations": True}
    env = RobosuiteEnvironment(TaskConfig.from_dict(value))
    writer = None
    try:
        obs = env.reset(200000)
        writer = EpisodeWriter(tmp_path, env.spec, obs, seed=200000, policy={"name": "zero"})
        for step in range(8):
            action = np.zeros(len(env.spec.action_names))
            result = env.step(action)
            assert result.diagnostics["physics"]["control_steps"] == step + 1
            assert len(result.diagnostics["physics"]["values"]) == 72
            writer.append(action, result)
        output = tmp_path / "physics.zip"
        writer.save(output, end_reason="truncated")
        episode = Episode(output)
        assert len(episode.diagnostics) == episode.steps == 8
        assert episode.diagnostics[-1]["physics"]["control_steps"] == 8
        assert episode.spec.task_metadata["physics"]["parameters"]["sliding_friction_scale"] == 1
        json.dumps(episode.diagnostics, allow_nan=False)
    finally:
        if writer:
            writer.close()
        env.close()


def test_native_object_gripper_contact_produces_nonzero_force_feedback():
    """Deliberate simulator overlap qualifies sensing; it does not demonstrate a grasp."""
    from robogogogo.workbench.contracts import TaskConfig
    from robogogogo.workbench.robosuite_backend import RobosuiteEnvironment

    value = config()
    value["kwargs"]["physics"] = {"observations": True}
    env = RobosuiteEnvironment(TaskConfig.from_dict(value))
    try:
        env.reset(123)
        physical = env.physics
        obj = physical.objects[0]
        target = physical.data.geom_xpos[sorted(physical.gripper_geoms)].mean(axis=0)
        pose = env.env.sim.data.get_joint_qpos(obj.joints[0]).copy()
        pose[:3] = target
        env.env.sim.data.set_joint_qpos(obj.joints[0], pose)
        env.env.sim.forward()
        _, packet = physical.sample()
        feedback = next(b for b in packet["bodies"] if b["name"] == obj.name)
        assert feedback["gripper_contact_count"] > 0
        assert feedback["gripper_normal_force_N"] > 0
        assert feedback["gripper_tangential_force_N"] > 0
        assert np.isfinite(feedback["gripper_normal_force_N"])
    finally:
        env.close()
