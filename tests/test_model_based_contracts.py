import pytest
from robogogogo_sdk.model_based import model_config, training_request, validate_request


def config():
    return {
        "backend": "robosuite",
        "task": "PickPlace",
        "robots": ["Kinova3"],
        "instruction": "Sort",
        "max_steps": 400,
    }


@pytest.mark.parametrize(
    "changed",
    [
        {"workers": 2},
        {"device": "cuda"},
        {"unknown": 1},
        {"buffer_size": 100},
        {"planner": {"horizon": 4}},
    ],
)
def test_model_based_request_rejects_unqualified_or_unknown_settings(changed):
    value = training_request(config())
    value.update(changed)
    with pytest.raises(ValueError):
        validate_request(value)


def test_model_configuration_preserves_upstream_1m_architecture_and_episodic_semantics():
    value = training_request(config())
    cfg = model_config(value, 186, 7)
    assert cfg["num_q"] == 2 and cfg["latent_dim"] == 128 and cfg["mlp_dim"] == 384
    assert cfg["episodic"] and cfg["mpc"] and not cfg["compile"]
    assert cfg["obs_shape"] == {"state": [186]}


def test_model_based_definition_accepts_its_own_runtime_and_preserves_native_interface():
    from robogogogo_sdk.model_based import PROFILE, RUNTIME, validate_definition
    from robogogogo_sdk.online import environment_contract, fingerprint

    native = {**config(), "control_hz": 20, "kwargs": {}}
    spec = {
        "config": native,
        "state_names": ["state"],
        "action_names": ["action"],
        "action_low": [-1],
        "action_high": [1],
        "action_semantics": {"units": "normalized"},
    }
    definition = {
        "schema": "robogogogo-online-environment-v1",
        "profile": PROFILE,
        "environment_spec": spec,
        "task_config": native,
        "contract_sha256": fingerprint(environment_contract(spec)),
        "runtime_versions": RUNTIME,
        "observation_kind": "state",
    }
    validate_definition(definition)
    definition["runtime_versions"] = {}
    with pytest.raises(ValueError):
        validate_definition(definition)
