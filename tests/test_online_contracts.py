"""Online training metadata is bounded and independent of learning frameworks."""

import copy
import subprocess
import sys

import pytest
from robogogogo_sdk.online import (
    RUNTIME,
    environment_contract,
    fingerprint,
    resume_contract,
    training_request,
    validate_definition,
    validate_request,
)


def environment():
    return {
        "backend": "robosuite",
        "task": "PickPlace",
        "robots": ["Kinova3"],
        "instruction": "Sort groceries",
        "control_hz": 20,
        "max_steps": 400,
        "kwargs": {},
    }


def test_online_sdk_imports_no_application_or_learning_frameworks():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import robogogogo_sdk.online; assert not {'robogogogo','robopolicy','torch','gymnasium','numpy'} & sys.modules.keys()",
        ],
        check=True,
    )


@pytest.mark.parametrize(
    "change",
    [
        {"workers": 0},
        {"workers": True},
        {"steps": 3},
        {"batch_size": 2000000},
        {"eval_seeds": [0]},
        {"eval_seeds": [200000, 200000]},
        {"eval_seeds": None},
        {"gamma": float("nan")},
        {"learning_rate": -1},
        {"her": True},
        {"unknown": 1},
    ],
)
def test_invalid_online_requests_reject_before_install_or_run(change):
    request = training_request(environment())
    request.update(change)
    with pytest.raises(ValueError):
        validate_request(request)


def test_resume_preserves_learning_semantics_and_allows_larger_budget():
    original = training_request(environment())
    extended = copy.deepcopy(original)
    extended["steps"] *= 2
    assert resume_contract(original) == resume_contract(extended)
    extended["environment"]["robots"] = ["Panda"]
    assert resume_contract(original) != resume_contract(extended)


def test_online_release_rejects_changed_native_task_and_action_meaning():
    spec = {
        "config": environment(),
        "state_names": ["eef.x"],
        "action_names": ["eef.dx"],
        "action_low": [-1],
        "action_high": [1],
        "action_semantics": {"units": "normalized"},
    }
    definition = {
        "schema": "robogogogo-online-environment-v1",
        "profile": "sb3-sac-state-v1",
        "environment_spec": spec,
        "task_config": copy.deepcopy(spec["config"]),
        "contract_sha256": fingerprint(environment_contract(spec)),
        "runtime_versions": RUNTIME,
        "observation_kind": "state",
    }
    validate_definition(definition)
    changed = copy.deepcopy(definition)
    changed["task_config"]["task"] = "Lift"
    with pytest.raises(ValueError, match="configuration"):
        validate_definition(changed)
    changed = copy.deepcopy(definition)
    changed["environment_spec"]["action_semantics"]["units"] = "metres"
    with pytest.raises(ValueError, match="contract changed"):
        validate_definition(changed)
