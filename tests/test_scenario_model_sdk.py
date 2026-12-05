"""Shared definitions remain finite portable JSON, independent of applications."""

import subprocess
import sys

import pytest
from robogogogo_sdk.scenarios import component_reference, scenario_hash, validate_component


def model():
    return dict(
        schema="roboscenario-component-v1",
        kind="robot",
        id="example/panda",
        version="1.0.0",
        name="Panda",
        capabilities=["arm"],
        requires=[],
        data=dict(
            arms=["right"],
            end_effectors=[],
            native={},
            controls=[
                dict(
                    id="osc",
                    space="eef",
                    frame="world",
                    units="m/rad",
                    dimensions=7,
                    frequency_hz=20,
                )
            ],
        ),
    )


def test_component_reference_is_content_addressed_and_returns_no_alias():
    value = model()
    a = component_reference(value)
    assert a["sha256"] == scenario_hash(dict(reversed(list(value.items()))))
    changed = validate_component(value)
    changed["data"]["controls"][0]["frame"] = "tool"
    assert component_reference(changed) != a
    assert value["data"]["controls"][0]["frame"] == "world"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import robogogogo_sdk.scenarios; assert not {'numpy','torch','jax','robogogogo','robopolicy','roboscenario'} & sys.modules.keys()",
        ],
        check=True,
    )


@pytest.mark.parametrize("fault", ["dimension", "version", "nan", "extra", "path"])
def test_invalid_robot_models_fail_before_any_runtime(fault):
    value = model()
    if fault == "dimension":
        value["data"]["controls"][0]["dimensions"] = 0
    if fault == "version":
        value["version"] = "latest"
    if fault == "nan":
        value["data"]["native"]["mass"] = float("nan")
    if fault == "extra":
        value["unknown"] = "x"
    if fault == "path":
        value["id"] = "example/../panda"
    with pytest.raises(ValueError):
        validate_component(value)
