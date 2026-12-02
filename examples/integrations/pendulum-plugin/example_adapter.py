"""A separately distributed adapter; imports the simulator only during execution."""


def create_environment(config):
    from robogogogo.workbench.gym_backend import GymEnvironment

    return GymEnvironment(config)
