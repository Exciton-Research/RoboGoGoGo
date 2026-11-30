"""Fresh simulations use 400 steps; saved explicit experiment budgets remain intact."""

import copy

from robogogogo.workbench.contracts import TaskConfig
from robogogogo.workbench.workflows.graph import presets, templates, validate_graph
from robogogogo.workbench.workflows.planning import generate
from robogogogo.workbench.workflows.recommendations import recommend_templates


def test_core_presets_templates_and_environment_recommendations_default_to_400_steps():
    assert (
        TaskConfig(backend="gymnasium", task="Pendulum-v1", instruction="Balance").max_steps == 400
    )
    for preset in presets():
        assert preset["config"]["max_steps"] == 400
        for option in recommend_templates({"preset": preset["id"]})["options"]:
            assert (
                next(n for n in option["graph"]["nodes"] if n["type"] == "rollout")["parameters"][
                    "steps"
                ]
                == 400
            )
    for template in templates():
        for node in template["graph"]["nodes"]:
            if node["type"] == "rollout":
                assert node["parameters"]["steps"] == 400
            if node["type"] == "planner":
                assert node["parameters"]["budget"] == 400


def test_missing_budgets_default_to_400_and_explicit_saved_budgets_are_preserved():
    graph = copy.deepcopy(next(t["graph"] for t in templates() if t["id"] == "policy"))
    rollout = next(n for n in graph["nodes"] if n["type"] == "rollout")
    del rollout["parameters"]["steps"]
    normalized, _ = validate_graph(graph)
    assert (
        next(n for n in normalized["nodes"] if n["type"] == "rollout")["parameters"]["steps"] == 400
    )
    rollout["parameters"]["steps"] = 40
    normalized, _ = validate_graph(graph)
    assert (
        next(n for n in normalized["nodes"] if n["type"] == "rollout")["parameters"]["steps"] == 40
    )
    assert generate({}, "Lift the cube", {}, {}, None)["steps"] == [
        {"instruction": "Lift the cube", "steps": 400}
    ]
