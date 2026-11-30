"""Every registered environment gets usable starters without changing its identity."""

import copy

import pytest
from fastapi.testclient import TestClient

from robogogogo.workbench.workflows.api import create_app
from robogogogo.workbench.workflows.graph import presets, task_config, validate_graph
from robogogogo.workbench.workflows.recommendations import recommend_templates


@pytest.mark.parametrize("scene", presets(), ids=lambda scene: scene["id"])
def test_all_environments_get_valid_templates_preserving_robots_tasks_objects_and_goal(scene):
    parameters = {"preset": scene["id"]}
    original = task_config(parameters).to_dict()
    result = recommend_templates(parameters, goal="Try this exact user instruction.")
    assert {option["id"] for option in result["options"]} >= {"policy", "dataset"}
    assert sum(option["recommended"] for option in result["options"]) == 1
    for option in result["options"]:
        graph, _ = validate_graph(option["graph"])
        config = next(n for n in graph["nodes"] if n["type"] == "task")["parameters"]["config"]
        for key in ("backend", "task", "robots", "instruction"):
            assert config[key] == original[key]
        for key, value in original["kwargs"].items():
            if key != "state_mode":
                assert config["kwargs"][key] == value
        assert (
            next(n for n in graph["nodes"] if n["type"] == "goal")["parameters"]["text"]
            == result["goal"]
        )
        if option["id"] in ("policy", "dataset"):
            assert config == original
            assert original["backend"] in option["requirements"]
    assert result["environment"] == original


def test_native_libero_recommends_real_policy_and_other_embodiments_get_explicit_fallback():
    libero = recommend_templates({"preset": "libero-spatial"})
    assert libero["has_native_policy"]
    recommended = next(option for option in libero["options"] if option["recommended"])
    assert recommended["id"] == "smolvla-libero"
    config = next(n for n in recommended["graph"]["nodes"] if n["type"] == "task")["parameters"][
        "config"
    ]
    assert tuple(config["camera_size"]) == (256, 256) and config["kwargs"]["state_mode"] == "eef"
    for preset in ("ur5e-lift", "maniskill-xarm", "panda-transfer"):
        result = recommend_templates({"preset": preset})
        assert not result["has_native_policy"]
        assert (
            next(option["id"] for option in result["options"] if option["recommended"]) == "policy"
        )
        assert all(
            not option["recommended"]
            for option in result["options"]
            if option["category"] == "experimental"
        )


def test_object_selection_and_custom_state_camera_configuration_survive_picker():
    parameters = {"preset": "ycb-mustard", "asset_ids": ["011_banana"]}
    result = recommend_templates(parameters, goal="Lift the banana.")
    for option in result["options"]:
        config = next(n for n in option["graph"]["nodes"] if n["type"] == "task")["parameters"][
            "config"
        ]
        assert config["kwargs"]["asset_ids"] == ["011_banana"]
    config = task_config({"preset": "ur5e-lift"}).to_dict()
    config["camera_size"] = [128, 96]
    config["control_hz"] = 10
    before = copy.deepcopy(config)
    result = recommend_templates({"config": config})
    assert config == before
    assert all(
        next(n for n in option["graph"]["nodes"] if n["type"] == "task")["parameters"]["config"]
        == task_config({"config": config}).to_dict()
        for option in result["options"]
    )


def test_sawyer_toolhang_offers_an_explicit_robot_switch_without_relabeling_compatibility():
    result = recommend_templates({"preset": "sawyer-tool-hang"})
    assert result["has_native_policy"] is False
    assert result["environment"]["robots"] == ("Sawyer",)
    alternative = next(
        option for option in result["alternatives"] if option["id"] == "diffusion-toolhang"
    )
    assert alternative["changes_environment"] is True
    assert alternative["robots"] == ["Panda"]
    validate_graph(alternative["graph"])


def test_picker_api_does_not_install_or_execute_and_rejects_invalid_environment(
    tmp_path, monkeypatch
):
    app = create_app(workspace=tmp_path / "jobs")
    with TestClient(app) as client:
        monkeypatch.setattr(
            app.state.jobs,
            "_ensure_runtime",
            lambda *args: pytest.fail("Picker must not install runtimes"),
        )
        response = client.post(
            "/api/workbench/recommendations", json={"parameters": {"preset": "ur5e-lift"}}
        )
        assert response.status_code == 200
        assert response.json()["options"][0]["recommended"] is True
        assert app.state.jobs.list() == []
        for request in (
            [],
            {},
            {"parameters": {"preset": "missing"}},
            {"parameters": {"preset": "ur5e-lift"}, "goal": ""},
        ):
            assert client.post("/api/workbench/recommendations", json=request).status_code == 422
