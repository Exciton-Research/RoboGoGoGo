"""Visible native scenes, typed VLA pairing and reference action conversion."""

import copy
import json

import numpy as np
import pytest

from robogogogo.workbench.live import ScenePublisher
from robogogogo.workbench.openvla_policy import OpenVLAPolicy, convert_action
from robogogogo.workbench.workflows.graph import templates, validate_graph
from robogogogo.workbench.workflows.models import RECIPES, recipe


def vla_graph():
    return copy.deepcopy(next(t["graph"] for t in templates() if t["id"] == "vla"))


def test_pretrained_workflow_pairs_one_model_robot_and_controller():
    graph, order = validate_graph(vla_graph())
    assert order.index("task") < order.index("adapter") < order.index("simulate")
    assert order.index("model") < order.index("adapter")
    assert len(RECIPES[0]["revision"]) == len(RECIPES[0]["code_revision"]) == 40


@pytest.mark.parametrize("preset", ["ur5e-lift", "maniskill-xarm", "libero-spatial"])
def test_wrong_robot_or_camera_is_rejected_before_downloading_weights(preset):
    graph = vla_graph()
    graph["nodes"][0]["parameters"]["preset"] = preset
    with pytest.raises(ValueError, match="requires|require|expects"):
        validate_graph(graph)


def test_distinct_adapter_and_simulation_robots_are_rejected():
    graph = vla_graph()
    other = copy.deepcopy(graph["nodes"][0])
    other["id"] = "other"
    graph["nodes"].append(other)
    for edge in graph["edges"]:
        if edge["target"] == "simulate" and edge["target_port"] == "task":
            edge["source"] = "other"
    with pytest.raises(ValueError, match="same robot"):
        validate_graph(graph)


@pytest.mark.parametrize(
    "input_gripper,expected", [(0.0, 1.0), (1.0, -1.0), (0.5, 0.0), (-1.0, 1.0)]
)
def test_reference_gripper_polarity_and_motion_are_preserved(input_gripper, expected):
    original = np.array([0.1, 0.2, 0.3, 0.01, 0.02, 0.03, input_gripper])
    converted = convert_action(original)
    np.testing.assert_array_equal(converted[:6], original[:6])
    assert converted[-1] == expected
    assert original[-1] == input_gripper


def test_invalid_actions_are_not_silently_padded_or_clipped():
    with pytest.raises(ValueError):
        convert_action([1, 2])
    with pytest.raises(ValueError):
        convert_action([float("nan")] * 7)


def test_invalid_environment_rejects_before_importing_or_loading_model():
    from test_workbench import spec

    model = OpenVLAPolicy("does-not-exist")
    with pytest.raises(ValueError, match="requires LIBERO"):
        model.reset(spec().to_dict())
    assert not model.loaded


def test_live_output_is_atomic_bounded_rgb_and_real_state(tmp_path):
    from test_workbench import observation, spec

    contract = spec()
    publisher = ScenePublisher(tmp_path / "scene.json")
    obs = observation(contract, 1)
    publisher.publish(contract, obs, phase="running", step=1, action=[0.1, 0.2, 0.3], force=True)
    value = json.loads((tmp_path / "scene.json").read_text())
    assert value["state"] == obs.state.tolist()
    assert value["simulation_time"] == 0.05
    assert value["images"]["head/left"].startswith("data:image/jpeg;base64,")
    assert value["action"] == [0.1, 0.2, 0.3]
    assert not (tmp_path / "scene.tmp").exists()


def test_huggingface_custom_weights_keep_reviewed_code_profile():
    value = recipe({"repository": "my-team/my-openvla", "revision": "main"})
    assert value["repository"] == "my-team/my-openvla"
    assert value["code_revision"] == RECIPES[0]["code_revision"]
    assert value["curated"] is False
    with pytest.raises(ValueError):
        recipe({"repository": "../bad"})


def test_native_rollout_can_publish_inside_its_output_directory(tmp_path):
    pytest.importorskip("gymnasium")
    from robogogogo.workbench.contracts import TaskConfig
    from robogogogo.workbench.runner import run_suite

    config = TaskConfig(
        backend="gymnasium",
        task="Pendulum-v1",
        instruction="Controlled numerical fixture.",
        kwargs={"action_semantics": {"representation": "motor torque", "units": ["N m"]}},
    )
    output = tmp_path / "run"
    result = run_suite(
        [config], [0], output, policy="zero", max_steps=2, live_output=output / "live.json"
    )
    assert result["errors"] == 0
    scene = json.loads((output / "live.json").read_text())
    assert scene["phase"] == "complete" and scene["step"] == 2
    assert scene["images"] == {}


def test_real_recorded_vla_contains_success_without_private_paths():
    import zipfile
    from importlib.resources import files

    from robogogogo.workbench.episodes import Episode

    path = files("robogogogo.workbench.workflows").joinpath("openvla-sample.zip")
    episode = Episode(path)
    assert episode.steps == 86
    assert episode.summary()["success"] is True
    assert episode.spec.config.backend == "libero"
    with zipfile.ZipFile(path) as archive:
        metadata = archive.read("episode.json").decode()
    assert "/home/" not in metadata and "/Users/" not in metadata
    assert episode.manifest["distribution"]["weights_revision"] == RECIPES[0]["revision"]


def test_scene_preview_and_recorded_frames_are_accessible_without_model_download(tmp_path):
    from fastapi.testclient import TestClient
    from test_visual_workflows import wait

    from robogogogo.workbench.workflows.api import create_app

    with TestClient(create_app(workspace=tmp_path)) as client:
        image = client.get("/api/workbench/previews/openvla-libero")
        assert image.status_code == 200 and image.headers["content-type"] == "image/jpeg"
        assert client.get("/api/workbench/previews/unknown").status_code == 404
        graph = next(t["graph"] for t in templates() if t["id"] == "vla-demo")
        result = client.post("/api/workbench/jobs", json=graph)
        assert result.status_code == 202
        job = wait(client.app.state.jobs, result.json()["id"])
        assert job["status"] == "succeeded"
        assert client.get(f"/api/workbench/jobs/{job['id']}/scene").json()["available"]
        recordings = client.get(f"/api/workbench/jobs/{job['id']}/recordings").json()
        assert recordings[0]["steps"] == 86 and recordings[0]["success"] is True
        frame = client.get(
            f"/api/workbench/jobs/{job['id']}/frame",
            params={"path": recordings[0]["path"], "index": 86},
        )
        assert frame.status_code == 200
        value = frame.json()["observation"]
        assert value["phase"] == "playback" and value["success"] is True
        assert value["step"] == 86 and value["simulation_time"] == 4.3
        assert value["policy"]["family"] == "openvla"
        assert (
            client.get(
                f"/api/workbench/jobs/{job['id']}/frame", params={"path": "job.json", "index": 0}
            ).status_code
            == 404
        )
        assert (
            client.get(
                f"/api/workbench/jobs/{job['id']}/frame",
                params={"path": recordings[0]["path"], "index": 99999},
            ).status_code
            == 422
        )


def test_failed_scene_blocks_unused_expensive_model_download(tmp_path, monkeypatch):
    from test_visual_workflows import wait

    from robogogogo.workbench.workflows.jobs import JobManager

    manager = JobManager(tmp_path)
    called = []

    def execute(identity, node, inputs, folder):
        called.append(node["type"])
        if node["type"] == "task":
            raise RuntimeError("Native renderer is unavailable")
        pytest.fail("No downstream model should download when its only environment failed")

    monkeypatch.setattr(manager, "_execute", execute)
    try:
        job = wait(manager, manager.submit(vla_graph())["id"])
        assert job["status"] == "failed"
        assert called == ["task"]
        assert job["nodes"]["model"]["status"] == "blocked"
    finally:
        manager.close()
