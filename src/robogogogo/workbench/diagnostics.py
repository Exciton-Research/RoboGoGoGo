"""Replay-linked measurements, separate from speculation about policy failure."""

import numpy as np

from .evaluation import evaluation_scope
from .policies import recorded_instruction


def analyze_episode(episode):
    data, spec = episode.data, episode.spec
    policy = episode.manifest.get("policy") or {}
    scope = evaluation_scope(
        policy=policy.get("name"),
        runtime=policy.get("runtime"),
        instruction=recorded_instruction(episode),
        native_instruction=spec.config.instruction,
    )
    findings = []
    success = episode.summary()["success"]
    findings.append(
        dict(
            category="native_target_reached"
            if success is True
            else "native_target_not_reached"
            if success is False
            else "outcome_unknown",
            message="The native task criterion was reached."
            if success is True
            else "The native task criterion was not reached before this episode ended."
            if success is False
            else "This environment provides no native task outcome. No success rate is inferred.",
            frame=episode.steps,
        )
    )
    # Select physical robot position channels; omit goals, clocks and previous commands.
    indices = [
        i
        for i, name in enumerate(spec.state_names)
        if (
            name in ("eef.x", "eef.y", "eef.z")
            or (
                "joint" in name.lower()
                and name.endswith(".position")
                and not name.startswith("command.")
            )
            or any(
                key in name.lower()
                for key in (
                    "joint_position",
                    "joint_pos",
                    "qpos",
                    "eef_position",
                    "eef_pos",
                    "ee_position",
                    "gripper_position",
                )
            )
        )
        and not any(
            key in name.lower() for key in ("goal", "target", "previous", "object", "velocity")
        )
    ]
    metrics = dict(
        steps=episode.steps, physical_state_channels=[spec.state_names[i] for i in indices]
    )
    if indices:
        states = data["state"][:, indices]
        displacement = np.max(np.abs(states - states[0]), axis=1)
        frame = int(np.argmax(displacement))
        metrics["max_robot_state_excursion"] = float(displacement[frame])
        findings.append(
            dict(
                category="low_robot_motion"
                if displacement[frame] < 1e-4
                else "robot_motion_measured",
                message=f"Maximum excursion across recorded robot position channels: {displacement[frame]:.6g} (native units). This measures motion, not task competence.",
                frame=frame,
            )
        )
    else:
        findings.append(
            dict(
                category="motion_unmeasured",
                message="No recognized robot position channels were recorded; physical motion cannot be inferred from generic state fields.",
                frame=None,
            )
        )
    semantics = str(spec.action_semantics).lower()
    delta_control = (
        any(token in semantics for token in ("delta", "velocity", "torque"))
        and "absolute" not in semantics
    )
    magnitudes = np.max(np.abs(data["action"]), axis=1)
    metrics["peak_action_magnitude"] = float(np.max(magnitudes))
    if delta_control and np.all(magnitudes < 1e-4):
        findings.append(
            dict(
                category="near_zero_commands",
                message="All recorded delta/velocity/torque commands are below 0.0001 in native units. This does not identify why the policy produced them.",
                frame=int(np.argmin(magnitudes)),
            )
        )
    diagnostics = getattr(episode, "diagnostics", [])
    grasp = [
        (i + 1, row["is_grasped"])
        for i, row in enumerate(diagnostics)
        if type(row.get("is_grasped")) is bool
    ]
    if grasp:
        first = next((frame for frame, value in grasp if value), None)
        if first is None:
            findings.append(
                dict(
                    category="grasp_not_detected",
                    message="The native grasp indicator stayed false during recorded steps. This does not establish a missed-grasp cause.",
                    frame=episode.steps,
                )
            )
        else:
            findings.append(
                dict(
                    category="grasp_detected",
                    message="The native simulator reported a grasp at this step.",
                    frame=first,
                )
            )
            lost = next((frame for frame, value in grasp if frame > first and not value), None)
            if lost:
                findings.append(
                    dict(
                        category="grasp_released",
                        message="The native grasp indicator became false after a detected grasp; release may be intentional.",
                        frame=lost,
                    )
                )
    else:
        findings.append(
            dict(
                category="grasp_unmeasured",
                message="This recording has no native grasp indicator; grasp quality is not inferred from images or action values.",
                frame=None,
            )
        )
    return dict(
        schema="robogogogo-diagnostics-v1",
        evaluation_scope=scope,
        metrics=metrics,
        findings=findings,
        limit="Measurements describe recorded evidence. They do not establish the cause of a failed task or evaluate an arbitrary language goal.",
    )
