"""Lazy built-ins and third-party environment entry points."""

from importlib import import_module, metadata, util

BUILTINS = {
    "robosuite": ("robosuite", "robogogogo.workbench.robosuite_backend", "RobosuiteEnvironment"),
    "libero": ("libero", "robogogogo.workbench.libero_backend", "LiberoEnvironment"),
    "maniskill": ("mani_skill", "robogogogo.workbench.maniskill_backend", "ManiSkillEnvironment"),
    "robocasa": ("robocasa", "robogogogo.workbench.robocasa_backend", "RoboCasaEnvironment"),
    "gymnasium": ("gymnasium", "robogogogo.workbench.gym_backend", "GymEnvironment"),
}


def providers():
    result = {
        name: dict(installed=util.find_spec(package) is not None, kind="builtin")
        for name, (package, _, _) in BUILTINS.items()
    }
    for entry in metadata.entry_points(group="robogogogo.environments"):
        if entry.name in result:
            raise ValueError(f"Environment plugin shadows a built-in: {entry.name}")
        result[entry.name] = dict(installed=True, kind="plugin")
    return result


def make_environment(config):
    if config.backend in BUILTINS:
        package, module, name = BUILTINS[config.backend]
        if util.find_spec(package) is None:
            raise ImportError(f"Install the optional {config.backend} backend before using it")
        return getattr(import_module(module), name)(config)
    entries = [
        e
        for e in metadata.entry_points(group="robogogogo.environments")
        if e.name == config.backend
    ]
    if len(entries) != 1:
        raise ValueError(f"Unknown or ambiguous environment backend: {config.backend}")
    return entries[0].load()(config)
