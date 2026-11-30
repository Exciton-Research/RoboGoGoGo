"""The former Panda example's physics, registered as a reusable Gymnasium task."""

from gymnasium.envs.registration import register, registry

if "RoboGoGoGoPandaPlace-v0" not in registry:
    register(
        id="RoboGoGoGoPandaPlace-v0",
        entry_point="robogogogo.environments.panda.environment:PandaTabletopEnv",
    )
