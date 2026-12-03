"""Versioned physical settings and units; no simulator or ML imports."""

import math

SCHEMA = "robogogogo-physics-v1"
PROFILE = "pick-place-contact-v1"
DEFAULTS = {"observations": False, "mass_scale": [1.0, 1.0], "friction_scale": [1.0, 1.0]}


def settings(value):
    if not isinstance(value, dict) or set(value) - DEFAULTS.keys():
        raise ValueError("Physics settings accept observations, mass_scale and friction_scale")
    result = {**DEFAULTS, **value}
    if type(result["observations"]) is not bool:
        raise ValueError("Physics observations must be boolean")
    for key in ("mass_scale", "friction_scale"):
        bounds = result[key]
        if type(bounds) in (int, float):
            bounds = [bounds, bounds]
        if (
            not isinstance(bounds, (list, tuple))
            or len(bounds) != 2
            or any(
                type(v) not in (int, float) or not math.isfinite(v) or not 0.25 <= v <= 4
                for v in bounds
            )
            or bounds[0] > bounds[1]
        ):
            raise ValueError(f"Physics {key} requires a scale or ordered range within 0.25–4")
        result[key] = list(map(float, bounds))
    return result


def interface_kwargs(kwargs):
    """Physical conditions are recorded separately from action/state meaning."""
    result = dict(kwargs)
    if "physics" in result:
        physical = settings(result.pop("physics"))
        if physical["observations"]:
            result["physics"] = {"observations": True, "profile": PROFILE}
    return result


def requires_physics(config):
    return "physics" in config.get("kwargs", {})
