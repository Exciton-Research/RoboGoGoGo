"""Farama Robotics manipulation, dexterity and maze-navigation tasks through their native Gym API."""

from dataclasses import replace
from importlib import import_module
from importlib.metadata import version

from .gym_backend import GymEnvironment

FETCH_TASKS = ("FetchReach-v4", "FetchPush-v4", "FetchPickAndPlace-v4", "FetchSlide-v4")
ROBOTICS_TASKS = {
    "AntMaze_UMaze-v5": ("Ant", 20),
    "PointMaze_UMaze-v3": ("PointRobot", 100),
    **{task: ("Fetch", 25) for task in FETCH_TASKS},
    **{
        task: ("ShadowHand", 25)
        for task in ("HandReach-v3", "HandManipulateBlock-v1", "HandManipulateBlockRotateZ-v1")
    },
    **{
        f"AdroitHand{name}-v1": ("AdroitHand", 100)
        for name in ("Door", "Hammer", "Pen", "Relocate")
    },
}


class RoboticsEnvironment(GymEnvironment):
    def __init__(self, config):
        import gymnasium as gym

        gym.register_envs(import_module("gymnasium_robotics"))
        profile = ROBOTICS_TASKS.get(config.task)
        if profile is None or config.robots != (profile[0],):
            raise ValueError("Choose the matching native Robotics task and robot")
        if set(config.kwargs) - {"camera_name"} or config.cameras not in ((), ("scene",)):
            raise ValueError("Gymnasium-Robotics accepts the scene camera and optional camera_name")
        if config.control_hz != profile[1]:
            raise ValueError(f"Native {config.task} runs at {profile[1]} Hz")
        kwargs = {
            "render_mode": "rgb_array",
            "width": config.camera_size[1],
            "height": config.camera_size[0],
            "state_keys": ["observation", "achieved_goal", "desired_goal"],
            "action_semantics": {
                "representation": "fetch_native_delta_eef",
                "frame": "world",
                "units": "normalized",
                "displacement_scale_m": 0.05,
                "gripper": "Native Fetch actuator command; fixed on non-grasp tasks",
            },
        }
        success_key = (
            "success" if profile[0] in ("AdroitHand", "Ant", "PointRobot") else "is_success"
        )
        kwargs["success_key"] = success_key
        if profile[0] != "Fetch":
            kwargs["action_semantics"] = {
                "representation": "normalized_joint_position_targets",
                "units": "normalized",
                "frame": "native actuator order",
                "mapping": "Native actuator control-range midpoint plus normalized action times half-range",
            }
        if profile[0] in ("Ant", "PointRobot"):
            kwargs["continuing_task"] = False
            kwargs["action_semantics"] = {
                "representation": "native_ant_motor_controls"
                if profile[0] == "Ant"
                else "native_planar_motor_controls",
                "units": "native normalized actuator controls",
                "frame": "native motor order",
                "controller": "Native Ant/Point robot dynamics; the maze retains its sampled numeric XY goal",
            }
        if config.cameras:
            kwargs["render_camera"] = "scene"
        if config.kwargs.get("camera_name"):
            kwargs["camera_name"] = config.kwargs["camera_name"]
        super().__init__(replace(config, cameras=(), kwargs=kwargs))
        self.config = config
        native = self.env

        class BooleanSuccess(gym.Wrapper):
            def step(self, action):
                state, reward, terminated, truncated, info = self.env.step(action)
                info = dict(info)
                if success_key in info:
                    if info[success_key] not in (0, 1, False, True):
                        raise ValueError("Invalid native Robotics success flag")
                    info[success_key] = bool(info[success_key])
                return state, reward, terminated, truncated, info

        self.env = BooleanSuccess(native)
        self.env.unwrapped.workbench_spec = {
            "action_names": ["eef.delta_x", "eef.delta_y", "eef.delta_z", "gripper.command"]
            if profile[0] == "Fetch"
            else [f"actuator.{i}" for i in range(self.env.action_space.shape[0])],
            "task_metadata": {
                "native_task": config.task,
                "uses_instruction": False,
                "observation_scope": (
                    "Native observation, achieved_goal and desired_goal including simulator object state"
                    if isinstance(self.env.observation_space, gym.spaces.Dict)
                    else "Native flat observation including simulator task/object state; no separate goal features"
                ),
                "success_evaluator": f"Native info.{success_key}",
            },
            "runtime_versions": {
                "gymnasium-robotics": version("gymnasium-robotics"),
                "gymnasium": gym.__version__,
                "mujoco": version("mujoco"),
            },
        }

    def reset(self, seed):
        observation = super().reset(seed)
        self.spec = replace(
            self.spec, backend_version=self.spec.runtime_versions["gymnasium-robotics"]
        )
        return observation
