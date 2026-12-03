import copy

import pytest
from robogogogo_sdk.physics import interface_kwargs, settings


@pytest.mark.parametrize(
    "value",
    [
        {"mass_scale": 0},
        {"friction_scale": [2, 1]},
        {"observations": 1},
        {"unknown": 1},
        {"mass_scale": float("nan")},
    ],
)
def test_invalid_physical_settings(value):
    with pytest.raises(ValueError):
        settings(value)


def test_physical_conditions_are_separate_from_observation_meaning():
    base = {"state_mode": "object"}
    altered = {**base, "physics": {"mass_scale": 2, "friction_scale": 0.5}}
    assert interface_kwargs(base) == interface_kwargs(altered)
    original = copy.deepcopy(altered)
    altered["physics"]["observations"] = True
    assert interface_kwargs(base) != interface_kwargs(altered)
    assert settings(original["physics"])["mass_scale"] == [2, 2]
    assert original["physics"] == {"mass_scale": 2, "friction_scale": 0.5}
