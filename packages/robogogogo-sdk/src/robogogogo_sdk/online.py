"""Portable online-learning requests and native SAC release contracts (data only)."""

import copy
import hashlib
import json
import math

PROFILE = "sb3-sac-state-v1"
RUNTIME = {
    "torch": "2.13.0",
    "stable-baselines3": "2.9.2",
    "gymnasium": "1.4.0",
    "robosuite": "1.5.2",
    "mujoco": "3.3.7",
    "numpy": "1.26.4",
    "gymnasium-robotics": "1.4.2",
}
DEFAULTS = {
    "steps": 250000,
    "workers": 4,
    "seed": 0,
    "batch_size": 256,
    "buffer_size": 100000,
    "learning_starts": 1000,
    "learning_rate": 0.0003,
    "gamma": 0.99,
    "tau": 0.005,
    "net_arch": [256, 256],
    "gradient_steps": 1,
    "eval_every": 25000,
    "checkpoint_every": 25000,
    "eval_seeds": [200000, 200001, 200002, 200003, 200004],
    "her": False,
    "normalize": True,
    "device": "cpu",
    "threads": 1,
}


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def training_request(environment, **options):
    value = {
        "schema": "robopolicy-online-request-v1",
        "algorithm": "sac",
        "environment": copy.deepcopy(environment),
        **copy.deepcopy(DEFAULTS),
        **options,
    }
    validate_request(value)
    return value


def validate_request(value):
    if (
        not isinstance(value, dict)
        or value.get("schema") != "robopolicy-online-request-v1"
        or value.get("algorithm") != "sac"
    ):
        raise ValueError("Use a versioned SAC online training request")
    if set(value) != {"schema", "algorithm", "environment", *DEFAULTS}:
        raise ValueError("Online request has missing or unknown settings")
    bounds = {
        "steps": (1, 100000000),
        "workers": (1, 16),
        "seed": (0, 99980),
        "batch_size": (2, 4096),
        "buffer_size": (100, 2000000),
        "learning_starts": (0, 10000000),
        "gradient_steps": (1, 16),
        "eval_every": (1, 100000000),
        "checkpoint_every": (1, 100000000),
        "threads": (1, 16),
    }
    for key, (low, high) in bounds.items():
        if type(value.get(key)) is not int or not low <= value[key] <= high:
            raise ValueError(f"Invalid online {key}: choose {low}–{high}")
    for key, low, high in [("learning_rate", 0, 0.1), ("gamma", 0, 1), ("tau", 0, 1)]:
        v = value.get(key)
        if type(v) not in (int, float) or not math.isfinite(v) or not low < v <= high:
            raise ValueError(f"Invalid online {key}")
    if value["steps"] % value["workers"]:
        raise ValueError("Interaction budget must be a multiple of the worker count")
    if value["batch_size"] > value["buffer_size"]:
        raise ValueError("Replay buffer must fit one batch")
    seeds = value.get("eval_seeds")
    if (
        not isinstance(seeds, list)
        or not 1 <= len(seeds) <= 100
        or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Use 1–100 distinct evaluation seeds")
    if any(s < 100000 for s in seeds):
        raise ValueError("Evaluation seeds must be >=100000, outside training reset seeds")
    if value["seed"] in seeds:
        raise ValueError("Training and evaluation seeds must differ")
    arch = value.get("net_arch")
    if (
        not isinstance(arch, list)
        or not 1 <= len(arch) <= 4
        or any(type(n) is not int or not 8 <= n <= 1024 for n in arch)
    ):
        raise ValueError("Use 1–4 bounded SAC hidden layers")
    if any(type(value[k]) is not bool for k in ("her", "normalize")) or value["device"] not in {
        "cpu",
        "cuda",
        "auto",
    }:
        raise ValueError("Invalid online normalization, HER or device setting")
    env = value.get("environment")
    if not isinstance(env, dict) or env.get("backend") not in {"robosuite", "gym-robotics"}:
        raise ValueError(
            "Online SAC currently supports robosuite and Gymnasium-Robotics manipulation"
        )
    if "physics" in env.get("kwargs", {}):
        from .physics import settings

        settings(env["kwargs"]["physics"])
        if env["backend"] != "robosuite" or not env.get("task", "").startswith("PickPlace"):
            raise ValueError("The physical contact profile currently requires native PickPlace")
    if env.get("backend") == "robosuite" and value["her"]:
        raise ValueError("HER requires a native GoalEnv with reward recomputation")
    if value["her"] and value["normalize"]:
        raise ValueError("HER currently uses unnormalized native goals; disable normalization")
    if not isinstance(env.get("robots"), (list, tuple)) or not env["robots"]:
        raise ValueError("Choose an explicit robot")
    if type(env.get("max_steps", 400)) is not int or not 1 <= env.get("max_steps", 400) <= 10000:
        raise ValueError("Choose a bounded episode horizon")
    return value


def resume_contract(request):
    return fingerprint(
        {
            k: v
            for k, v in request.items()
            if k not in {"steps", "eval_every", "checkpoint_every", "eval_seeds"}
        }
    )


def environment_contract(spec):
    from .physics import interface_kwargs

    config = spec["config"]
    return {
        "backend": config["backend"],
        "task": config["task"],
        "robots": config["robots"],
        "control_hz": config["control_hz"],
        "kwargs": interface_kwargs(config["kwargs"]),
        **{
            k: spec[k]
            for k in (
                "state_names",
                "action_names",
                "action_low",
                "action_high",
                "action_semantics",
            )
        },
    }


def validate_definition(value):
    if value.get("schema") != "robogogogo-online-environment-v1" or value.get("profile") != PROFILE:
        raise ValueError("Unsupported online environment binding")
    spec = value.get("environment_spec", {})
    if spec.get("config", {}).get("backend") not in {"robosuite", "gym-robotics"} or not spec.get(
        "state_names"
    ):
        raise ValueError("Online release needs its complete native environment specification")
    if value.get("contract_sha256") != fingerprint(environment_contract(spec)):
        raise ValueError("Online observation/action contract changed")
    if fingerprint(value.get("task_config")) != fingerprint(spec["config"]):
        raise ValueError("Online task configuration differs from its environment specification")
    if value.get("runtime_versions") != RUNTIME:
        raise ValueError("Unsupported online native runtime versions")
    if value.get("observation_kind") not in {"state", "goal"}:
        raise ValueError("Unsupported SAC observation structure")
    return value
