"""Bounded native TD-MPC2 requests and model configuration; no ML imports."""

import copy

from .online import RUNTIME as SAC_RUNTIME
from .online import fingerprint
from .online import validate_request as validate_sac_request

PROFILE = "tdmpc2-state-v1"
RUNTIME = {**SAC_RUNTIME, "tensordict": "0.8.3"}
UPSTREAM = "332f19e4aba4bffe2dc736f45ea7f7bdc585903a"
PLANNER = {"horizon": 3, "samples": 64, "elites": 8, "policy_trajectories": 8, "iterations": 3}
DEFAULTS = {
    "steps": 250000,
    "workers": 1,
    "seed": 0,
    "batch_size": 256,
    "buffer_size": 100000,
    "learning_starts": 1000,
    "learning_rate": 0.0003,
    "tau": 0.01,
    "eval_every": 25000,
    "checkpoint_every": 25000,
    "eval_seeds": [200000, 200001, 200002, 200003, 200004],
    "device": "cpu",
    "threads": 1,
    "planner": PLANNER,
}


def training_request(environment, **options):
    value = {
        "schema": "robopolicy-model-based-request-v1",
        "algorithm": "tdmpc2",
        "environment": copy.deepcopy(environment),
        **copy.deepcopy(DEFAULTS),
        **copy.deepcopy(options),
    }
    validate_request(value)
    return value


def validate_request(value):
    if (
        not isinstance(value, dict)
        or value.get("schema") != "robopolicy-model-based-request-v1"
        or value.get("algorithm") != "tdmpc2"
        or set(value) != {"schema", "algorithm", "environment", *DEFAULTS}
    ):
        raise ValueError("Use a versioned native TD-MPC2 request with known settings")
    from .online import training_request as sac_request

    common = {k: v for k, v in value.items() if k in DEFAULTS and k != "planner"}
    validate_sac_request(sac_request(value["environment"], **common))
    if value["workers"] != 1 or value["device"] != "cpu":
        raise ValueError("The qualified TD-MPC2 profile uses one native CPU worker")
    if value["environment"].get("backend") != "robosuite":
        raise ValueError("TD-MPC2 currently requires a native robosuite state task")
    plan = value["planner"]
    limits = {
        "horizon": (1, 8),
        "samples": (16, 512),
        "elites": (2, 64),
        "policy_trajectories": (0, 32),
        "iterations": (1, 8),
    }
    if not isinstance(plan, dict) or set(plan) != set(limits):
        raise ValueError("Invalid TD-MPC2 planner settings")
    for key, (low, high) in limits.items():
        if type(plan[key]) is not int or not low <= plan[key] <= high:
            raise ValueError(f"Invalid TD-MPC2 planner {key}")
    if plan["elites"] > plan["samples"] or plan["policy_trajectories"] >= plan["samples"]:
        raise ValueError("Planner elites/priors must fit the candidate count")
    if value["environment"].get("max_steps", 400) < plan["horizon"]:
        raise ValueError("Episode horizon must fit a learned-model trajectory")
    if value["buffer_size"] < value["environment"].get("max_steps", 400):
        raise ValueError("Replay must fit one native episode")
    return value


def resume_contract(value):
    return fingerprint(
        {
            k: v
            for k, v in value.items()
            if k not in {"steps", "eval_every", "checkpoint_every", "eval_seeds"}
        }
    )


def model_config(request, state_dim, action_dim):
    """Upstream 1M architecture; explicit CPU/planning settings and native horizon."""
    validate_request(request)
    if (
        type(state_dim) is not int
        or not 1 <= state_dim <= 10000
        or type(action_dim) is not int
        or not 1 <= action_dim <= 64
    ):
        raise ValueError("Invalid bounded TD-MPC2 state/action dimensions")
    p = request["planner"]
    return {
        "device": "cpu",
        "lr": request["learning_rate"],
        "enc_lr_scale": 0.3,
        "multitask": False,
        "episodic": True,
        "iterations": p["iterations"],
        "action_dim": action_dim,
        "episode_length": request["environment"].get("max_steps", 400),
        "discount_denom": 5,
        "discount_min": 0.95,
        "discount_max": 0.995,
        "horizon": p["horizon"],
        "compile": False,
        "mpc": True,
        "obs": "state",
        "obs_shape": {"state": [state_dim]},
        "task_dim": 0,
        "num_enc_layers": 2,
        "enc_dim": 256,
        "mlp_dim": 384,
        "latent_dim": 128,
        "simnorm_dim": 8,
        "num_q": 2,
        "num_bins": 101,
        "vmin": -10.0,
        "vmax": 10.0,
        "bin_size": 0.2,
        "dropout": 0.01,
        "log_std_min": -10,
        "log_std_max": 2,
        "num_samples": p["samples"],
        "num_elites": p["elites"],
        "num_pi_trajs": p["policy_trajectories"],
        "min_std": 0.05,
        "max_std": 2.0,
        "temperature": 0.5,
        "tau": request["tau"],
        "rho": 0.5,
        "entropy_coef": 0.0001,
        "grad_clip_norm": 20,
        "consistency_coef": 20,
        "reward_coef": 0.1,
        "termination_coef": 1,
        "value_coef": 0.1,
        "batch_size": request["batch_size"],
    }


def validate_definition(definition):
    from .online import PROFILE as SAC_PROFILE
    from .online import validate_definition as validate_sac_definition

    if definition.get("profile") != PROFILE or definition.get("runtime_versions") != RUNTIME:
        raise ValueError("Unsupported TD-MPC2 native profile")
    candidate = {**definition, "profile": SAC_PROFILE, "runtime_versions": SAC_RUNTIME}
    validate_sac_definition(candidate)
    if definition["observation_kind"] != "state":
        raise ValueError("TD-MPC2 requires a flat native state observation")
    return definition
