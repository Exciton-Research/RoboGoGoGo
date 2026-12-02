"""Build compatible starter graphs around the user's environment, without setup."""

import copy

from .graph import task_config, templates, validate_graph
from .models import RECIPES, model_config, validate_pair


def recommend_templates(parameters, *, goal=None):
    if not isinstance(parameters, dict):
        raise ValueError("Select an environment before choosing a template")
    config = task_config(parameters)
    goal = config.instruction if goal is None else goal
    if not isinstance(goal, str) or not goal.strip() or len(goal) > 1000:
        raise ValueError("Enter a goal of 1–1000 characters")
    values = {value["id"]: value for value in templates()}
    options = []

    def add(identity, environment, reason, *, recommended=False):
        value = copy.deepcopy(values[identity])
        if identity in ("policy", "dataset"):
            value["requirements"] = f"Local {config.backend} simulator" + (
                " and LeRobot export runtime"
                if identity == "dataset"
                else "; installs on first run"
            )
        graph = value["graph"]
        next(n for n in graph["nodes"] if n["type"] == "task")["parameters"] = {
            "config": environment.to_dict()
        }
        for node in graph["nodes"]:
            if node["type"] == "goal":
                node["parameters"]["text"] = goal.strip()
        graph["name"] = f"{config.task} · {graph['name']}"[:120]
        validate_graph(graph)
        options.append({**value, "reason": reason, "recommended": recommended})

    for identity in (
        "smolvla-libero",
        "vla",
        "pi05-libero",
        "ufactory-ddpg-reach",
        "diffusion-toolhang",
        "sb3-panda-push",
        "sb3-panda-pick-place",
    ):
        recipe_id = "openvla-libero-spatial" if identity == "vla" else identity
        item = next(item for item in RECIPES if item["id"] == recipe_id)
        environment = model_config(config, item)
        try:
            validate_pair(item, environment)
        except ValueError:
            continue
        add(
            identity,
            environment,
            "Native LIBERO adapter with a smaller checkpoint download. Compatibility is not a model-performance ranking."
            if identity == "smolvla-libero"
            else "This checkpoint has an adapter for the selected native environment.",
            recommended=not options,
        )
    native = bool(options)
    if any(option["id"] == "smolvla-libero" for option in options):
        item = next(item for item in RECIPES if item["id"] == "smolvla-libero")
        add(
            "planned-policy",
            model_config(config, item),
            "Add a manual or provider instruction planner before the native SmolVLA policy.",
        )
    add(
        "policy",
        config,
        "Check native robot movement. No verified learned-policy recipe is registered for this environment."
        if not native
        else "Check movement without loading model weights.",
        recommended=not native,
    )
    add(
        "dataset",
        config,
        "Record and export this environment's native observations and actions. The starter uses random controls.",
    )
    if config.backend == "robosuite" and config.kwargs.get("policy_profile") == "libero-osc":
        item = next(item for item in RECIPES if item["id"] == "smolvla-libero")
        environment = model_config(config, item, experimental_transfer=True)
        try:
            validate_pair({**item, "experimental_transfer": True}, environment)
            add(
                "smolvla-transfer",
                environment,
                "Explicit experimental transfer. The local sample ran without execution errors but did not solve Lift.",
            )
        except ValueError:
            pass
    alternatives = []
    if not native:
        for item in RECIPES:
            if not item.get("preset") or item["status"] not in (
                "verified",
                "native-smoke-verified",
            ):
                continue
            other = task_config({"preset": item["preset"]})
            if other.task == config.task:
                value = copy.deepcopy(values[item["id"]])
                alternatives.append(
                    {**value, "robots": list(other.robots), "changes_environment": True}
                )
    return {
        "environment": config.to_dict(),
        "goal": goal.strip(),
        "has_native_policy": native,
        "options": options,
        "alternatives": alternatives,
        "basis": "Recommendations use declared adapter compatibility and setup requirements, not a performance ranking.",
    }
