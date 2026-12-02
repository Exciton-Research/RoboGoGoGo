"""Native simulator discovery and setup receipts without importing physics engines."""

from .runtime_status import read_receipt, runtime_python

SIMULATORS = {
    "raisim": (
        "RaiSim2",
        "Native articulated-body physics and Rayrai RGB through a licensed local SDK.",
        "https://github.com/raisimTech/raisim2Lib",
        "Licensed SDK and activation required; Python adapter provided, native execution unverified here.",
    ),
    "genesis": (
        "Genesis World",
        "Native Panda joint control, rigid-body contact and offscreen RGB.",
        "https://github.com/Genesis-Embodied-AI/genesis-world",
        "CPU by default; first native kernel compilation can take several minutes.",
    ),
    "dm-control": (
        "DeepMind Control Suite",
        "Native locomotion, manipulation and control tasks with MuJoCo cameras.",
        "https://github.com/google-deepmind/dm_control",
        "Native task timing and actuator controls; rewards do not imply task success.",
    ),
    "metaworld": (
        "MetaWorld",
        "Native V3 Sawyer manipulation tasks, seeded MT1 sampling and native success feedback.",
        "https://github.com/Farama-Foundation/Metaworld",
        "Uses full native state and numeric goals; no task-solving policy bundled.",
    ),
    "gym-robotics": (
        "Gymnasium-Robotics",
        "Fetch manipulation, Shadow/Adroit dexterity, Ant and Point robot maze navigation.",
        "https://github.com/Farama-Foundation/Gymnasium-Robotics",
        "Native controls and success feedback; no language interpretation.",
    ),
    "pybullet-drones": (
        "PyBullet Drones",
        "Native quadrotor dynamics, motor RPM controls and CPU RGB recording.",
        "https://github.com/utiasDSL/gym-pybullet-drones",
        "Motor controls are RPM targets; a flight controller or learned policy is separate.",
    ),
    "playground": (
        "MuJoCo Playground",
        "Native robot-learning environments through Playground and REAF.",
        "https://github.com/google-deepmind/mujoco_playground",
        "Pinned native framework version; model-specific controls and observations.",
    ),
    "robosuite": (
        "robosuite",
        "MuJoCo manipulation scenes with native single- and multi-robot controllers.",
        "https://github.com/ARISE-Initiative/robosuite",
        "Controller and model compatibility depend on the selected scene.",
    ),
    "libero": (
        "LIBERO",
        "Native language-conditioned manipulation benchmarks and cameras.",
        "https://github.com/Lifelong-Robot-Learning/LIBERO",
        "Assets and compatible checkpoints download separately.",
    ),
    "maniskill": (
        "ManiSkill",
        "SAPIEN manipulation tasks and scanned household-object scenes.",
        "https://github.com/haosulab/ManiSkill",
        "Camera rendering needs compatible graphics; assets have separate terms.",
    ),
    "robocasa": (
        "RoboCasa",
        "Native kitchen and mobile-manipulation environments.",
        "https://github.com/robocasa/robocasa",
        "Kitchen assets and compatible model controls require separate setup.",
    ),
    "gymnasium": (
        "Gymnasium task bridge",
        "Continuous-control tasks and declared native robot environments.",
        "https://github.com/Farama-Foundation/Gymnasium",
        "Each task retains its native simulator and observation/action contract.",
    ),
}


def simulator_catalog(workspace, checkout=None):
    from importlib.resources import files

    from .workflows.graph import presets

    scenes = presets()
    previews = files("robogogogo.workbench.workflows").joinpath("previews")
    result = []
    for identity, (name, description, source, requirements) in sorted(
        SIMULATORS.items(), key=lambda item: item[0] == "raisim"
    ):
        selected = [p for p in scenes if p["config"]["backend"] == identity]
        python, origin = runtime_python(workspace, checkout, identity)
        receipt = read_receipt(python)
        state = "setup_recorded" if receipt and receipt.get("status") == "ready" else "setup_on_run"
        if identity == "raisim":
            state = "sdk_required"
        result.append(
            {
                "id": identity,
                "name": name,
                "description": description,
                "source": source,
                "requirements": requirements,
                "setup_state": state,
                "runtime_origin": origin,
                "scenes": [
                    {
                        "id": p["id"],
                        "name": p["name"],
                        "task": p["config"]["task"],
                        "robots": p["config"].get("robots", []),
                        "preview_available": previews.joinpath(p["id"] + ".jpg").is_file(),
                    }
                    for p in selected
                ],
            }
        )
    return {
        "simulators": result,
        "scope": "Runtime setup receipts and shipped native scenes. Task-solving policies and licensed SDK readiness are checked separately.",
    }
