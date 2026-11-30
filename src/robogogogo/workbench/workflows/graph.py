"""Portable, typed robotics workflows. Validation runs before any installation."""

import copy
import json
import math
import re
from dataclasses import replace
from importlib.resources import files

from ..contracts import TaskConfig

SCHEMA = "robogogogo-workflow-v1"
# Port names are also their artifact types; one value per input.
NODES = {
    "goal": dict(name="Goal", inputs=[], outputs=["goal"], color="#e7b567"),
    "planner": dict(
        name="Plan robot instructions",
        inputs=["goal", "task", "scene"],
        optional_inputs=["task", "scene"],
        outputs=["plan"],
        color="#a7b6ff",
    ),
    "model": dict(name="Load policy model", inputs=[], outputs=["model"], color="#b7a3ff"),
    "adapter": dict(
        name="Robot action adapter",
        inputs=["model", "task", "goal", "plan"],
        optional_inputs=["goal", "plan"],
        outputs=["policy"],
        color="#73bcec",
    ),
    "viewer": dict(name="Robot viewer", inputs=["scene"], outputs=["viewer"], color="#72bbdb"),
    "task": dict(name="Robot & environment", inputs=[], outputs=["task", "scene"], color="#76a9ff"),
    "policy": dict(
        name="Robot policy",
        inputs=["goal", "plan"],
        optional_inputs=["goal", "plan"],
        outputs=["policy"],
        color="#b7a3ff",
    ),
    "rollout": dict(
        name="Run simulation",
        inputs=["task", "policy"],
        outputs=["run", "episodes"],
        color="#4f8cff",
    ),
    "selection": dict(name="Selected episodes", inputs=[], outputs=["episodes"], color="#72bbdb"),
    "sample": dict(name="Recorded sample", inputs=[], outputs=["run", "episodes"], color="#72bbdb"),
    "report": dict(name="Inspect episode", inputs=["run"], outputs=["report"], color="#72bbdb"),
    "dataset": dict(
        name="Export LeRobot", inputs=["episodes"], outputs=["dataset"], color="#b9a4f5"
    ),
}


def presets():
    return json.loads(files(__package__).joinpath("presets.json").read_text())


def task_config(parameters):
    if "config" in parameters:
        config = TaskConfig.from_dict(parameters["config"])
    else:
        values = {item["id"]: item for item in presets()}
        if parameters.get("preset") not in values:
            raise ValueError("Choose a simulation task")
        config = TaskConfig.from_dict(values[parameters["preset"]]["config"])
    if config.backend not in {"robosuite", "gymnasium", "libero", "maniskill", "robocasa"}:
        raise ValueError("Workflow tasks require a built-in simulator backend")
    if "asset_ids" in parameters:
        if config.backend != "maniskill" or config.task != "PickSingleYCB-v1":
            raise ValueError("YCB object selection requires a ManiSkill PickSingleYCB scene")
        selected = parameters["asset_ids"]
        available = json.loads(files(__package__).joinpath("ycb-objects.json").read_text())
        if (
            not isinstance(selected, list)
            or any(not isinstance(value, str) for value in selected)
            or len(set(selected)) != len(selected)
            or not set(selected) <= {row["id"] for row in available}
        ):
            raise ValueError("Choose distinct supported YCB object IDs")
        kwargs = {key: value for key, value in config.kwargs.items() if key != "asset_ids"}
        if selected:
            kwargs["asset_ids"] = selected
        config = replace(config, kwargs=kwargs)
    return config


def validate_graph(value):
    """Return a normalized copy and its execution order, or an actionable error."""
    graph = copy.deepcopy(value)
    if not isinstance(graph, dict) or graph.get("schema") != SCHEMA:
        raise ValueError(f"Expected workflow schema {SCHEMA}")
    if not isinstance(graph.get("name"), str) or not 1 <= len(graph["name"].strip()) <= 120:
        raise ValueError("Give the workflow a name of 1–120 characters")
    nodes, edges = graph.get("nodes"), graph.get("edges")
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= 64:
        raise ValueError("A workflow needs 1–64 nodes")
    if not isinstance(edges, list) or len(edges) > 128:
        raise ValueError("A workflow supports up to 128 connections")
    by_id = {}
    for node in nodes:
        if not isinstance(node, dict) or not re.fullmatch(
            r"[a-zA-Z0-9_-]{1,64}", node.get("id", "")
        ):
            raise ValueError("Node IDs must contain letters, numbers, underscores or hyphens")
        identity = node["id"]
        if identity in by_id:
            raise ValueError(f"Duplicate node ID: {identity}")
        kind = node.get("type")
        if kind not in NODES:
            raise ValueError(f"Unknown node type: {kind}")
        params = node.setdefault("parameters", {})
        if not isinstance(params, dict):
            raise ValueError(f"{identity}: node parameters must be an object")
        if (
            kind in ("adapter", "policy")
            and "instruction" in params
            and (not isinstance(params["instruction"], str) or len(params["instruction"]) > 1000)
        ):
            raise ValueError("Instruction must be a string of up to 1000 characters")
        position = node.setdefault("position", dict(x=0, y=0))
        if not isinstance(position, dict) or any(
            type(position.get(k)) not in (int, float) or not math.isfinite(position[k])
            for k in ("x", "y")
        ):
            raise ValueError(f"{identity}: node position must be finite")
        if kind == "planner":
            from .planning import validate_planner

            validate_planner(params)
        elif kind == "task":
            task_config(params)
            if params.get("model_release") is not None:
                from .model_releases import validate_source

                validate_source(params["model_release"], pinned=True)
        elif kind == "goal":
            value = params.get("text")
            if not isinstance(value, str) or not value.strip() or len(value) > 1000:
                raise ValueError("Enter a goal of 1–1000 characters")
        elif kind == "model":
            from .models import recipe, validate_local_checkpoint

            item = recipe(params)
            if item.get("local_path"):
                validate_local_checkpoint(item)
            params.setdefault("device", item.get("default_device", "cuda"))
            if item["runtime"] in ("ufactory", "diffusion-toolhang") and params["device"] != "cpu":
                raise ValueError("This reviewed policy runtime runs on CPU")
            if params.get("device", "cuda") not in ("cuda", "cpu"):
                raise ValueError("Select CPU or CUDA for model inference")
        elif kind == "adapter":
            if type(params.get("experimental_transfer", False)) is not bool:
                raise ValueError("Experimental transfer must be true or false")
            if params.get("profile", "auto") not in (
                "auto",
                "openvla-libero",
                "lerobot-libero",
                "ufactory-reach",
                "diffusion-toolhang-state",
            ):
                raise ValueError("Choose a supported robot conversion profile")
            if "instruction" in params and (
                not isinstance(params["instruction"], str) or len(params["instruction"]) > 1000
            ):
                raise ValueError("Instruction must be a string of up to 1000 characters")
        elif kind == "policy":
            timeout = params.get("timeout", 600)
            if (
                type(timeout) not in (int, float)
                or not math.isfinite(timeout)
                or not 1 <= timeout <= 3600
            ):
                raise ValueError(f"{identity}: policy timeout must be between 1 and 3600 seconds")
            policy = params.setdefault("kind", "zero")
            if policy not in (
                "motion",
                "zero",
                "random",
                "python",
                "lerobot",
                "process",
                "release",
            ):
                raise ValueError(
                    f"{identity}: choose motion, zero, random, Python or LeRobot policy"
                )
            if policy == "release":
                from .model_releases import validate_source

                validate_source(params, pinned=True)
            if policy == "process":
                command = params.get("command")
                if (
                    not isinstance(command, list)
                    or not command
                    or len(command) > 64
                    or any(not isinstance(value, str) or not value for value in command)
                ):
                    raise ValueError("Model process command must be a nonempty JSON argument list")
            if policy == "python" and not re.fullmatch(
                r"[a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*:[a-zA-Z_]\w*", params.get("factory", "")
            ):
                raise ValueError(f"{identity}: Python policy needs module:factory")
            if policy == "lerobot":
                if params.get("expected_local_file_sha256") is not None:
                    from ..checkpoint_files import validate_fingerprints

                    validate_fingerprints(params["expected_local_file_sha256"])
                if any(
                    not isinstance(params.get(k), str) or not params[k].strip()
                    for k in ("checkpoint",)
                ):
                    raise ValueError(f"{identity}: LeRobot needs a checkpoint")
                if not isinstance(params.get("contract"), dict) and not isinstance(
                    params.get("dataset"), str
                ):
                    raise ValueError(
                        "LeRobot needs an inline training contract or dataset provenance path"
                    )
                if params.get("contract") is not None:
                    contract = params["contract"]
                    if not isinstance(contract.get("dataset_contract"), dict) or not isinstance(
                        contract.get("camera_keys"), dict
                    ):
                        raise ValueError("Import the training dataset robogogogo.json contract")
                revision = params.get("revision")
                if revision is not None and (
                    not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision)
                ):
                    raise ValueError("Pin a remote LeRobot checkpoint to its immutable commit SHA")
                if params.get("device", "cpu") not in ("cpu", "cuda"):
                    raise ValueError(f"{identity}: choose cpu or cuda for model inference")
        elif kind == "rollout":
            seeds = params.setdefault("seeds", [0])
            if (
                not isinstance(seeds, list)
                or not 1 <= len(seeds) <= 32
                or any(type(s) is not int or s < 0 or s >= 2**32 for s in seeds)
                or len(set(seeds)) != len(seeds)
            ):
                raise ValueError(f"{identity}: use 1–32 distinct nonnegative seeds below 2^32")
            steps = params.setdefault("steps", 400)
            if type(steps) is not int or not 1 <= steps <= 10000:
                raise ValueError(f"{identity}: steps must be between 1 and 10000")
        elif kind == "selection":
            if not isinstance(params.get("selection"), str) or not re.fullmatch(
                r"[a-f0-9]{32}", params["selection"]
            ):
                raise ValueError("Choose a saved dataset selection")
        elif kind == "sample":
            if params.get("sample", "ur5e") not in ("ur5e", "openvla"):
                raise ValueError("Choose a bundled recorded sample")
        elif kind == "dataset":
            if type(params.get("videos", False)) is not bool:
                raise ValueError(f"{identity}: videos must be true or false")
        by_id[identity] = node
    incoming = {identity: {} for identity in by_id}
    outgoing = {identity: [] for identity in by_id}
    edge_ids = set()
    for edge in edges:
        if not isinstance(edge, dict):
            raise ValueError("Connections must be objects")
        source, target = edge.get("source"), edge.get("target")
        if source not in by_id or target not in by_id:
            raise ValueError("A connection refers to a missing node")
        if source == target:
            raise ValueError("A node cannot connect to itself")
        output, port = edge.get("source_port"), edge.get("target_port")
        if (
            output not in NODES[by_id[source]["type"]]["outputs"]
            or port not in NODES[by_id[target]["type"]]["inputs"]
            or output != port
        ):
            raise ValueError(f"Incompatible connection: {source}.{output} → {target}.{port}")
        if port in incoming[target]:
            raise ValueError(f"{target}: input {port} already has a connection")
        edge_id = edge.setdefault("id", f"{source}-{output}-{target}-{port}")
        if not isinstance(edge_id, str) or edge_id in edge_ids:
            raise ValueError("Connection IDs must be distinct strings")
        edge_ids.add(edge_id)
        incoming[target][port] = source
        outgoing[source].append(target)
    for identity, node in by_id.items():
        definition = NODES[node["type"]]
        missing = (
            set(definition["inputs"])
            - set(definition.get("optional_inputs", []))
            - incoming[identity].keys()
        )
        if missing:
            raise ValueError(
                f"{NODES[node['type']]['name']} ({identity}): connect {', '.join(sorted(missing))}"
            )
    from .models import recipe, validate_pair

    for identity, node in by_id.items():
        if (
            node["type"] == "planner"
            and node["parameters"].get("images")
            and "scene" not in incoming[identity]
        ):
            raise ValueError(
                "Connect a robot/environment scene before enabling planner camera sharing"
            )
        if node["type"] == "adapter":
            model = by_id[incoming[identity]["model"]]
            task = by_id[incoming[identity]["task"]]
            if model["type"] != "model" or task["type"] != "task":
                raise ValueError("Adapters require a model loader and robot/environment node")
            item = recipe(model["parameters"])
            if node["parameters"].get("experimental_transfer"):
                item["experimental_transfer"] = True
            if node["parameters"].get("profile", "auto") not in ("auto", item["adapter"]):
                raise ValueError(
                    "Selected conversion profile differs from the connected model recipe"
                )
            validate_pair(item, task_config(task["parameters"]))
        if node["type"] == "rollout":
            policy_source = by_id[incoming[identity]["policy"]]
            if (
                policy_source["type"] == "adapter"
                and incoming[policy_source["id"]]["task"] != incoming[identity]["task"]
            ):
                raise ValueError("Connect the same robot/environment to the adapter and simulation")
    remaining = {identity: len(values) for identity, values in incoming.items()}
    queue = [identity for identity in by_id if not remaining[identity]]
    order = []
    while queue:
        identity = queue.pop(0)
        order.append(identity)
        for child in outgoing[identity]:
            remaining[child] -= 1
            if remaining[child] == 0:
                queue.append(child)
    if len(order) != len(nodes):
        raise ValueError("Workflow contains a cycle; connect nodes in execution order")
    if not any(
        node["type"] in ("rollout", "report", "dataset", "viewer", "planner") for node in nodes
    ) and not any(
        n["type"] == "policy" and n["parameters"].get("kind") == "release" for n in nodes
    ):
        raise ValueError("Add a simulation, inspection or export node to execute")
    return graph, order


def templates():
    examples = {p["id"]: p["config"]["instruction"] for p in presets()}

    def node(identity, node_type, x, y, **params):
        return dict(id=identity, type=node_type, position=dict(x=x, y=y), parameters=params)

    def edge(source, port, target):
        return dict(
            id=f"{source}-{port}-{target}",
            source=source,
            target=target,
            source_port=port,
            target_port=port,
        )

    sample = dict(
        schema=SCHEMA,
        name="Explore a recorded episode",
        nodes=[
            node("sample", "sample", 40, 130),
            node("inspect", "report", 390, 130),
            node("goal", "goal", 40, 330, text=examples["ur5e-lift"]),
        ],
        edges=[edge("sample", "run", "inspect")],
    )
    live = dict(
        schema=SCHEMA,
        name="Check robot motion or connect your policy",
        nodes=[
            node("task", "task", 20, 30, preset="ur5e-lift"),
            node("policy", "policy", 20, 250, kind="motion"),
            node("simulate", "rollout", 350, 130, seeds=[0], steps=400),
            node("inspect", "report", 680, 130),
            node("goal", "goal", 20, 490, text=examples["ur5e-lift"]),
        ],
        edges=[
            edge("goal", "goal", "policy"),
            edge("task", "task", "simulate"),
            edge("policy", "policy", "simulate"),
            edge("simulate", "run", "inspect"),
        ],
    )
    collect = copy.deepcopy(live)
    collect["name"] = "Collect a reusable dataset"
    collect["nodes"][1]["parameters"]["kind"] = "random"
    collect["nodes"][2]["parameters"]["seeds"] = [0, 1]
    collect["nodes"][3]["position"]["y"] = 40
    collect["nodes"].append(node("export", "dataset", 680, 270, videos=False))
    collect["edges"].append(edge("simulate", "episodes", "export"))
    vla = dict(
        schema=SCHEMA,
        name="Run pretrained OpenVLA locally",
        nodes=[
            node("task", "task", 20, 30, preset="openvla-libero"),
            node("model", "model", 20, 280, recipe="openvla-libero-spatial", device="cuda"),
            node("adapter", "adapter", 350, 220, profile="openvla-libero"),
            node("simulate", "rollout", 680, 100, steps=400, seeds=[0]),
            node("viewer", "viewer", 350, 10),
            node("inspect", "report", 1010, 100),
            node("goal", "goal", 20, 520, text=examples["openvla-libero"]),
        ],
        edges=[
            edge("goal", "goal", "adapter"),
            edge("task", "task", "adapter"),
            edge("task", "task", "simulate"),
            edge("task", "scene", "viewer"),
            edge("model", "model", "adapter"),
            edge("adapter", "policy", "simulate"),
            edge("simulate", "run", "inspect"),
        ],
    )
    recorded_vla = dict(
        schema=SCHEMA,
        name="Watch a real pretrained VLA rollout",
        nodes=[
            node("sample", "sample", 40, 130, sample="openvla"),
            node("inspect", "report", 390, 130),
            node("goal", "goal", 40, 330, text=examples["openvla-libero"]),
        ],
        edges=[edge("sample", "run", "inspect")],
    )
    from .models import RECIPES, model_config

    added = []
    for item in RECIPES[1:]:
        graph = copy.deepcopy(vla)
        graph["name"] = f"Run {item['name']} locally"
        task = next(n for n in graph["nodes"] if n["type"] == "task")
        task["parameters"] = {
            "config": model_config(
                task_config(
                    {"preset": item["preset"]} if item.get("preset") else task["parameters"]
                ),
                item,
            ).to_dict()
        }
        next(n for n in graph["nodes"] if n["type"] == "model")["parameters"] = {
            "recipe": item["id"],
            "device": item.get("default_device", "cuda"),
        }
        next(n for n in graph["nodes"] if n["type"] == "adapter")["parameters"] = {
            "profile": "auto"
        }
        next(n for n in graph["nodes"] if n["type"] == "goal")["parameters"]["text"] = task_config(
            task["parameters"]
        ).instruction
        next(n for n in graph["nodes"] if n["type"] == "rollout")["parameters"]["seeds"] = [
            item.get("example_seed", 0)
        ]
        added.append(dict(id=item["id"], description=item["description"], graph=graph))
    transfer = copy.deepcopy(added[0]["graph"])
    transfer["name"] = "Test SmolVLA transfer to robosuite"
    task = next(n for n in transfer["nodes"] if n["type"] == "task")
    task["parameters"] = {
        "config": model_config(
            task_config({"preset": "panda-transfer"}), RECIPES[1], experimental_transfer=True
        ).to_dict()
    }
    next(n for n in transfer["nodes"] if n["type"] == "goal")["parameters"]["text"] = (
        "Lift the cube off the table."
    )
    next(n for n in transfer["nodes"] if n["type"] == "adapter")["parameters"][
        "experimental_transfer"
    ] = True
    added.append(
        dict(
            id="smolvla-transfer",
            description="Experimental: test a LIBERO-trained checkpoint in robosuite with declared world-frame OSC and EEF observation conversion. Task success is not guaranteed.",
            graph=transfer,
        )
    )
    planned = copy.deepcopy(added[0]["graph"])
    planned["name"] = "Plan instructions, then run a policy"
    planned["nodes"].append(
        node("planner", "planner", 350, 470, provider="manual", budget=400, images=False)
    )
    planned["edges"].append(edge("goal", "goal", "planner"))
    planned["edges"].append(edge("task", "task", "planner"))
    planned["edges"].append(edge("task", "scene", "planner"))
    planned["edges"].append(edge("planner", "plan", "adapter"))
    added.append(
        dict(
            id="planned-policy",
            description="Reviewable manual/OpenAI/Claude instruction plan connected to your chosen robot policy. The starter uses SmolVLA with its native LIBERO adapter.",
            graph=planned,
        )
    )
    values = [
        dict(
            id="sample",
            description="No simulator or GPU needed. Inspect real recorded RGB and robot state.",
            graph=sample,
        ),
        dict(
            id="policy",
            description="Scripted movement check. Connect a trained policy to attempt the task; this starter ignores the goal.",
            graph=live,
        ),
        dict(
            id="dataset",
            description="Run multiple seeds and export aligned data through the LeRobot SDK.",
            graph=collect,
        ),
        dict(
            id="vla",
            description="A robot, physical scene and published Hugging Face VLA running on your GPU. First model download is ~15 GB.",
            graph=vla,
        ),
        dict(
            id="vla-demo",
            description="Recorded OpenVLA controls the real LIBERO simulation and reaches the task goal. No model download or GPU needed for playback.",
            graph=recorded_vla,
        ),
        *added,
    ]

    details = {
        "diffusion-toolhang": (
            "models",
            "CPU; 144 MB publisher checkpoint and isolated robosuite 1.4.1 runtime",
            "Trained ToolHang assembly policy with full simulator state. The starter uses checked publisher test seed 100001 and a 400-step cap. Other initial states may require the published 700-step budget. Does not interpret language.",
        ),
        "ufactory-ddpg-reach": (
            "models",
            "CPU; 26 MB checkpoint and PyBullet assets",
            "Runs the pinned vendor DDPG policy against the native xArm6 numeric reach target; does not follow language.",
        ),
        "vla-demo": (
            "basics",
            "No simulator, GPU or model download",
            "Plays a saved OpenVLA episode. Editing the goal does not change this recording.",
        ),
        "sample": (
            "basics",
            "No simulator, GPU or model download",
            "Inspects a saved episode. Editing the goal does not change this recording.",
        ),
        "policy": (
            "basics",
            "Local robosuite simulator; installs on first run",
            "Scripted motion check. It moves the robot without following language goals.",
        ),
        "dataset": (
            "basics",
            "Local robosuite and LeRobot export runtimes",
            "Collects random-control episodes and exports them. Connect a learned policy for goal-directed demonstrations.",
        ),
        "vla": (
            "models",
            "NVIDIA CUDA GPU; approximately 15.1 GB of checkpoint weights",
            "Runs new OpenVLA inference with your goal in LIBERO.",
        ),
        "smolvla-libero": (
            "models",
            "NVIDIA CUDA GPU; approximately 0.91 GB of checkpoint weights plus backbone",
            "Runs new SmolVLA inference with your goal in LIBERO.",
        ),
        "pi05-libero": (
            "models",
            "NVIDIA CUDA GPU; approximately 9.36 GB of checkpoint weights",
            "Runs new π0.5 inference with your goal in LIBERO. First download can take several minutes.",
        ),
        "planned-policy": (
            "models",
            "SmolVLA requirements; manual planner needs no API key",
            "A manual instruction plan controls SmolVLA. OpenAI/Claude require a configured provider connection.",
        ),
        "smolvla-transfer": (
            "experimental",
            "SmolVLA requirements and the robosuite Panda adapter",
            "Tests transfer outside LIBERO. The local 220-step test ran but did not solve Lift.",
        ),
    }
    for value in values:
        value["category"], value["requirements"], value["behavior"] = details[value["id"]]
    return values
