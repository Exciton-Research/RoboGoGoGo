"""Lazy built-ins and third-party environment entry points."""

import re
from importlib import import_module, metadata, util

BUILTINS = {
    "playground": (
        "mujoco_playground",
        "robogogogo.workbench.playground_backend",
        "PlaygroundEnvironment",
    ),
    "pybullet-drones": (
        "gym_pybullet_drones",
        "robogogogo.workbench.drones_backend",
        "DronesEnvironment",
    ),
    "raisim": ("raisimpy", "robogogogo.workbench.raisim_backend", "RaiSimEnvironment"),
    "genesis": ("genesis", "robogogogo.workbench.genesis_backend", "GenesisEnvironment"),
    "dm-control": ("dm_control", "robogogogo.workbench.dm_control_backend", "DMControlEnvironment"),
    "metaworld": ("metaworld", "robogogogo.workbench.metaworld_backend", "MetaWorldEnvironment"),
    "gym-robotics": (
        "gymnasium_robotics",
        "robogogogo.workbench.robotics_backend",
        "RoboticsEnvironment",
    ),
    "robosuite": ("robosuite", "robogogogo.workbench.robosuite_backend", "RobosuiteEnvironment"),
    "libero": ("libero", "robogogogo.workbench.libero_backend", "LiberoEnvironment"),
    "maniskill": ("mani_skill", "robogogogo.workbench.maniskill_backend", "ManiSkillEnvironment"),
    "robocasa": ("robocasa", "robogogogo.workbench.robocasa_backend", "RoboCasaEnvironment"),
    "gymnasium": ("gymnasium", "robogogogo.workbench.gym_backend", "GymEnvironment"),
}


def environment_plugins():
    from .runtime_status import RUNTIMES

    result = {}
    for entry in metadata.entry_points(group="robogogogo.environments"):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", entry.name):
            raise ValueError(f"Invalid environment plugin name: {entry.name}")
        if entry.name in BUILTINS or entry.name in RUNTIMES:
            raise ValueError(
                f"Environment plugin shadows a built-in or reserved runtime: {entry.name}"
            )
        if entry.name in result:
            raise ValueError(f"Ambiguous environment plugin: {entry.name}")
        result[entry.name] = entry
    return result


def providers():
    result = {
        name: dict(
            installed=util.find_spec(package) is not None,
            kind="builtin",
            adapter=f"{module}:{factory}",
        )
        for name, (package, module, factory) in BUILTINS.items()
    }
    for name, entry in environment_plugins().items():
        distribution = getattr(entry, "dist", None)
        result[name] = dict(
            installed=True,
            kind="plugin",
            adapter=getattr(entry, "value", None),
            distribution=(
                {"name": distribution.metadata["Name"], "version": distribution.version}
                if distribution is not None
                else None
            ),
            requirements=list(distribution.requires or []) if distribution is not None else [],
        )
    return result


def make_environment(config):
    if config.backend in BUILTINS:
        package, module, name = BUILTINS[config.backend]
        if util.find_spec(package) is None:
            if config.backend == "raisim":
                from .raisim_backend import SETUP_MESSAGE

                raise ImportError(SETUP_MESSAGE)
            raise ImportError(f"Install the optional {config.backend} backend before using it")
        return getattr(import_module(module), name)(config)
    entry = environment_plugins().get(config.backend)
    if entry is None:
        raise ValueError(f"Unknown environment backend: {config.backend}; install its adapter")
    return entry.load()(config)
