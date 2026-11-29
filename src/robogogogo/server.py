"""Local Studio launcher. Domain services live in robogogogo.studio."""

from pathlib import Path

from .studio.api import create_app
from .studio.schemas import Command
from .studio.workspace import Studio

__all__ = ["create_app", "Studio", "Command", "main"]


def main():
    import argparse

    import jax
    import uvicorn

    parser = argparse.ArgumentParser(
        description="robogogogo Studio — local TypeScript + Python/JAX workbench"
    )
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--projects", type=Path, default=Path.cwd() / "runs" / "studio")
    parser.add_argument(
        "--ros-joints", help="Register a read-only ROS 2 backend with this JointState topic"
    )
    parser.add_argument(
        "--ros-camera",
        action="append",
        default=[],
        metavar="NAME=TOPIC",
        help="CompressedImage topic; repeat for head and wrist cameras",
    )
    parser.add_argument("--ros-domain-id", type=int, default=None)
    parser.add_argument(
        "--hardware-profile", type=Path, help="Measured ROS hardware calibration profile JSON"
    )
    parser.add_argument("--ros-camera-info", action="append", default=[], metavar="NAME=TOPIC")
    parser.add_argument(
        "--robot-profile", type=Path, help="Single dual-arm deployment identity JSON"
    )
    parser.add_argument(
        "--test-execution",
        action="store_true",
        help="Enable coordinated command test backend; never connects physical actuators",
    )
    args = parser.parse_args()
    from .robot.profile import RobotProfile

    try:
        robot_profile = (
            RobotProfile.load(args.robot_profile) if args.robot_profile else RobotProfile()
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))
    backends, profiles = {}, {}
    info_topics = {}
    for entry in args.ros_camera_info:
        if "=" not in entry:
            parser.error("CameraInfo format is NAME=/camera/camera_info")
        name, topic = entry.split("=", 1)
        if name in info_topics:
            parser.error("CameraInfo names must be unique")
        info_topics[name] = topic
    if info_topics and not args.ros_joints:
        parser.error("--ros-camera-info requires --ros-joints")
    if args.hardware_profile and not args.ros_joints:
        parser.error("--hardware-profile requires --ros-joints")
    if args.ros_camera and not args.ros_joints:
        parser.error("--ros-camera requires --ros-joints")
    if args.ros_joints:
        from robogogogo.robot.ros2 import ROS2Backend

        cameras = {}
        for entry in args.ros_camera:
            if "=" not in entry:
                parser.error("Camera format is NAME=/topic/image/compressed")
            name, topic = entry.split("=", 1)
            if name in cameras:
                parser.error("Camera names must be unique")
            cameras[name] = topic
        try:
            ROS2Backend(
                joint_topic=args.ros_joints,
                cameras=cameras,
                domain_id=args.ros_domain_id,
                camera_info_topics=info_topics,
            )
        except ValueError as error:
            parser.error(str(error))
        backends["ros2"] = lambda: ROS2Backend(
            joint_topic=args.ros_joints,
            cameras=cameras,
            domain_id=args.ros_domain_id,
            camera_info_topics=info_topics,
            localization_chain=(
                profiles["ros2"].localization["tf_chain"]
                if "ros2" in profiles and profiles["ros2"].localization
                else None
            ),
        )
    if args.hardware_profile:
        from robogogogo.robot.calibration import CalibrationProfile

        try:
            profiles["ros2"] = CalibrationProfile.load(args.hardware_profile)
            if set(profiles["ros2"].cameras) != set(cameras):
                raise ValueError("ROS camera names must exactly match the calibration profile")
        except (ValueError, KeyError, OSError) as error:
            parser.error(str(error))
    if not 1024 <= args.port <= 65535:
        parser.error("port must be between 1024 and 65535")
    jax.config.update("jax_enable_x64", True)
    print(
        f"RoboGoGoGo prototype Studio: http://127.0.0.1:{args.port}/simulation/ (warming up JAX)",
        flush=True,
    )
    uvicorn.run(
        create_app(
            project_dir=args.projects,
            hardware_backends=backends,
            hardware_profiles=profiles,
            robot_profile=robot_profile,
            test_execution=args.test_execution,
        ),
        host="127.0.0.1",
        port=args.port,
    )


if __name__ == "__main__":
    main()
