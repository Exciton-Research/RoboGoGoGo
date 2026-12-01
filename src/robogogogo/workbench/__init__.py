"""Backend-neutral simulation, policy evaluation, and episode collection."""

from importlib import import_module

__all__ = ["EnvironmentSpec", "Observation", "StepResult", "TaskConfig"]


def __getattr__(name):
    # Metadata, asset-cache and launcher workers do not need NumPy contracts.
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(".contracts", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
