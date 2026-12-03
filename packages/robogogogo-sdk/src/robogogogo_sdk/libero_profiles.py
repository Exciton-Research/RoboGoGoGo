"""Data-only PI05/LIBERO execution profile shared by producer and consumer."""

import copy

PROFILE = "pi05-libero-v1"
MODEL_RUNTIME = {"lerobot": "0.7.0", "torch": "2.14.1", "transformers": "5.22.2"}
DATASET = {"repo_id": "lerobot/libero", "revision": "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"}
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
INSTRUCTION = "pick up the black bowl between the plate and the ramekin and place it on the plate"


def task_config(*, task="libero_spatial/0", instruction=INSTRUCTION, steps=280):
    return {
        "backend": "libero",
        "task": task,
        "instruction": instruction,
        "robots": ["Panda"],
        "control_hz": 20,
        "max_steps": steps,
        "cameras": ["agentview", "robot0_eye_in_hand"],
        "camera_size": [256, 256],
        "kwargs": {
            "state_mode": "eef",
            "settle_steps": 10,
            "settle_action": [0, 0, 0, 0, 0, 0, -1],
        },
    }


def validate_policy(config):
    """Dimensions alone are insufficient: require the qualified native PI05 semantics."""
    inputs, outputs = config.get("input_features", {}), config.get("output_features", {})
    expected = {
        "observation.state": ("STATE", [8]),
        "observation.images.image": ("VISUAL", [3, 256, 256]),
        "observation.images.image2": ("VISUAL", [3, 256, 256]),
    }
    if (
        config.get("type") != "pi05"
        or any(
            inputs.get(key, {}).get("type") != kind
            or list(inputs.get(key, {}).get("shape", [])) != shape
            for key, (kind, shape) in expected.items()
        )
        or outputs.get("action") != {"type": "ACTION", "shape": [7]}
        or config.get("n_action_steps") != 10
        or config.get("use_relative_actions", False)
        or config.get("normalization_mapping")
        != {"STATE": "MEAN_STD", "ACTION": "MEAN_STD", "VISUAL": "IDENTITY"}
        or config.get("use_visual_memory", False)
        or config.get("use_proprioceptive_memory", False)
    ):
        raise ValueError("Policy differs from the qualified PI05 LIBERO observation/action profile")


def definition(source, config):
    validate_policy(config)
    features = source.get("features", {})
    if (
        any(source.get(k) != v for k, v in DATASET.items())
        or features.get("observation.state", {}).get("shape") != [8]
        or features.get("action", {}).get("shape") != [7]
        or any(
            features.get(k, {}).get("shape") != [256, 256, 3]
            for k in ("observation.images.image", "observation.images.image2")
        )
    ):
        raise ValueError("PI05 LIBERO binding requires the pinned native LIBERO dataset")
    return {
        "schema": "robopolicy-libero-environment-v1",
        "profile": PROFILE,
        "task_config": task_config(),
        "allowed_suites": list(SUITES),
        "model_runtime": copy.deepcopy(MODEL_RUNTIME),
        "state_representation": "eef_pos_axisangle_gripper",
        "camera_transform": "Native OpenGL RGB rotated 180 degrees before the saved processors",
        "actions": "7D native OSC_POSE world-frame relative controller input; translation scale .05 and rotation scale .5, gripper last",
        "scope": "Execution compatibility across the declared suites; task competence requires separate evaluation.",
    }


def validate_definition(value):
    if (
        value.get("schema") != "robopolicy-libero-environment-v1"
        or value.get("profile") != PROFILE
        or value.get("model_runtime") != MODEL_RUNTIME
        or value.get("allowed_suites") != list(SUITES)
        or value.get("state_representation") != "eef_pos_axisangle_gripper"
    ):
        raise ValueError("Environment differs from the qualified PI05 LIBERO profile")
    config = value.get("task_config", {})
    task = config.get("task", "").split("/")
    if (
        len(task) != 2
        or task[0] not in SUITES
        or not task[1].isdigit()
        or not 0 <= int(task[1]) < 10
    ):
        raise ValueError("Choose a declared LIBERO suite/task")
    instruction, steps = config.get("instruction"), config.get("max_steps")
    if (
        not isinstance(instruction, str)
        or not instruction.strip()
        or type(steps) is not int
        or not 1 <= steps <= 10000
    ):
        raise ValueError("LIBERO profile needs an instruction and bounded step cap")
    if config != task_config(task=config["task"], instruction=instruction, steps=steps):
        raise ValueError(
            "LIBERO cameras, robot, state or controller settings differ from the execution profile"
        )
