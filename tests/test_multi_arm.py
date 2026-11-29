"""Single/multi-arm embodiments, isolated commands, and aligned VLA data."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fixtures import models

from robogogogo import control, urdf
from robogogogo import spatial as sp
from robogogogo.embodiment import resolve_arms


@pytest.mark.parametrize("count", [1, 2, 3])
def test_arm_groups_cover_multiple_branches(count):
    model = urdf.loads(models.multi_arm_urdf(count)).model
    arms = resolve_arms(model)
    assert len(arms) == count
    assert sorted(i for arm in arms for i in arm.joint_indices) == list(range(count * 6))
    pose = sp.forward_kinematics(model, model.home)
    assert len({tuple(np.asarray(pose.position[arm.body])) for arm in arms}) == count


def test_multigoal_ik_supports_shared_ancestor():
    builder = sp.ModelBuilder()
    root = builder.add_link("torso", axis=(0, 0, 1), inertia=np.eye(3) * 0.1)
    for name, offset in [("left", -0.4), ("right", 0.4)]:
        builder.add_link(
            name,
            parent=root,
            joint="prismatic",
            axis=(1, 0, 0),
            origin=(0, offset, 0),
            inertia=np.eye(3) * 0.1,
            limits=(-1, 1),
        )
    model = builder.build()
    arms = resolve_arms(model)
    assert arms[0].joint_indices[0] == arms[1].joint_indices[0] == 0
    desired = jnp.array([0.15, 0.2, 0.1])
    targets = jnp.stack([sp.point_position(model, desired, arm.body) for arm in arms])
    q, errors = jax.jit(
        lambda goals: control.inverse_kinematics_targets(
            model, goals, tuple(arm.body for arm in arms), model.home
        )
    )(targets)
    assert np.max(errors) < 1e-5
    assert np.isfinite(q).all()


def test_one_reached_arm_is_not_task_success():
    from robogogogo.vla import Episode

    episode = Episode(
        "Reach both",
        [0, 0, 0],
        joint_names=["left", "right"],
        joint_kinds=["revolute"] * 2,
        dt=0.002,
        substeps=5,
        arms=[dict(name="left", body=0), dict(name="right", body=1)],
        targets={"left": [0, 0, 0], "right": [0, 0, 0]},
    )
    before = {"state": dict(time=0)}
    after = {"state": dict(positions=[[0, 0, 0], [0.1, 0, 0]], q=[0, 0], qd=[0, 0], time=0.1)}
    episode.append_action(
        requested=[0, 0],
        applied=[0, 0],
        ticks=10,
        source="manual",
        previous=before,
        following=after,
    )
    assert not episode.success
    assert episode.actions[-1]["target_errors"] == {"left": 0, "right": 0.1}
