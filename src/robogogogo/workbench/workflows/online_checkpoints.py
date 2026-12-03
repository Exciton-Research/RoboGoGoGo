"""Bind a stopped learner's data-only checkpoint to a fresh native simulation."""

import copy

from .graph import SCHEMA, validate_graph
from .trained_policies import checked_file, fingerprint, read


def checkpoint_workflow(work, request, runtime_python, identity):
    latest = read(work / "latest.json")
    receipt_path = checked_file(work, latest["checkpoint"] + "/checkpoint.json", latest["sha256"])
    folder = receipt_path.parent
    receipt = read(receipt_path)
    algorithm = request.get("algorithm", "sac")
    expected = (
        "robopolicy-model-based-checkpoint-v1"
        if algorithm == "tdmpc2"
        else "robopolicy-online-checkpoint-v1"
    )
    if (
        receipt.get("schema") != expected
        or type(receipt.get("steps")) is not int
        or receipt["steps"] < 0
    ):
        raise ValueError("Choose a complete native learner checkpoint")
    # Only inference files are read. Private replay, optimizer and RNG state stay untouched.
    for name in ("model.safetensors", "environment.json", "actor.json", "normalization.json"):
        checked_file(folder, name, receipt["files"][name])
    definition = read(folder / "environment.json")
    if algorithm == "tdmpc2":
        from robogogogo_sdk.model_based import validate_definition
    else:
        from robogogogo_sdk.online import validate_definition
    validate_definition(definition)
    if read(folder / "actor.json").get("algorithm") != algorithm:
        raise ValueError("Checkpoint algorithm differs from the saved experiment")
    config = copy.deepcopy(definition["task_config"])
    from robogogogo_sdk.physics import settings

    from ..contracts import TaskConfig

    expected_config = TaskConfig.from_dict(request["environment"]).to_dict()
    kwargs = expected_config.setdefault("kwargs", {})
    # Training disables cameras and declares these native state/reset defaults.
    # Normalize the request only; the saved definition itself must match exactly.
    if expected_config["backend"] == "robosuite":
        if expected_config["task"].startswith("PickPlace"):
            kwargs.setdefault("physics", {"observations": False})
        kwargs.update(state_mode="object", reset_mode="reuse")
        kwargs.setdefault("reward_shaping", True)
    if "physics" in kwargs:
        kwargs["physics"] = settings(kwargs["physics"])

    def physical(value):
        return {key: item for key, item in value.items() if key not in {"cameras", "camera_size"}}

    if fingerprint(physical(config)) != fingerprint(physical(expected_config)):
        raise ValueError("Checkpoint robot/environment differs from its saved experiment")
    adapter = "tdmpc2-native" if algorithm == "tdmpc2" else "sb3-online"
    config["cameras"] = ["agentview"] if config["backend"] == "robosuite" else ["scene"]
    config["camera_size"] = [320, 480]
    nodes = [
        {
            "id": "task",
            "type": "task",
            "position": {"x": 20, "y": 20},
            "parameters": {"config": config, "native_policy_adapter": adapter},
        },
        {
            "id": "goal",
            "type": "goal",
            "position": {"x": 20, "y": 280},
            "parameters": {"text": config["instruction"]},
        },
        {
            "id": "policy",
            "type": "policy",
            "position": {"x": 350, "y": 250},
            "parameters": {
                "kind": "process",
                "adapter": adapter,
                "command": [
                    str(runtime_python),
                    "-m",
                    "robogogogo.workbench.model_based_policy"
                    if algorithm == "tdmpc2"
                    else "robogogogo.workbench.sac_policy",
                    "--checkpoint",
                    str(folder),
                    "--checkpoint-sha256",
                    latest["sha256"],
                ],
                "timeout": 120,
            },
        },
        {
            "id": "simulate",
            "type": "rollout",
            "position": {"x": 680, "y": 100},
            "parameters": {"steps": config["max_steps"], "seeds": [request["eval_seeds"][0]]},
        },
        {"id": "inspect", "type": "report", "position": {"x": 1000, "y": 100}, "parameters": {}},
    ]
    edges = [
        {
            "id": f"{a}-{port}-{b}",
            "source": a,
            "target": b,
            "source_port": port,
            "target_port": port,
        }
        for a, port, b in [
            ("task", "task", "simulate"),
            ("goal", "goal", "policy"),
            ("policy", "policy", "simulate"),
            ("simulate", "run", "inspect"),
        ]
    ]
    graph, _ = validate_graph(
        {
            "schema": SCHEMA,
            "name": f"{', '.join(config['robots'])} · {config['task']} · checkpoint {receipt['steps']}",
            "nodes": nodes,
            "edges": edges,
        }
    )
    return {
        "graph": graph,
        "checkpoint": {
            "training_run": identity,
            "steps": receipt["steps"],
            "receipt_sha256": latest["sha256"],
        },
    }
