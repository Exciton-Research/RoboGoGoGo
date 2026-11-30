"""Recipe compatibility changes preprocessing, never robot identity or task goals."""

import copy
import json

import pytest

from robogogogo.workbench.workflows.graph import task_config, templates, validate_graph
from robogogogo.workbench.workflows.models import RECIPES, model_config, validate_pair


def test_custom_checkpoint_retains_its_base_adapter_recipe_and_actual_revision(tmp_path):
    from robogogogo.workbench.workflows.models import recipe

    remote = recipe(
        {"recipe": "smolvla-libero", "repository": "example/my-smolvla", "revision": "my-commit"}
    )
    assert remote["id"].startswith("custom-checkpoint-")
    assert remote["base_recipe"] == "smolvla-libero"
    assert remote["revision"] == "my-commit"
    assert remote["status"] == "unverified" and "5/6" not in remote["validation"]
    local = recipe({"recipe": "pi05-libero", "local_path": str(tmp_path)})
    assert local["base_recipe"] == "pi05-libero" and local["revision"] is None
    assert local["status"] == "unverified" and "6/6" not in local["validation"]


def test_custom_model_adapter_sends_base_recipe_and_resolved_revision_to_worker(
    tmp_path, monkeypatch
):
    from robogogogo.workbench.workflows.jobs import JobManager
    from robogogogo.workbench.workflows.models import recipe

    jobs = JobManager(tmp_path / "jobs")
    try:
        item = recipe(
            {
                "recipe": "smolvla-libero",
                "repository": "example/custom",
                "revision": "resolved-revision",
            }
        )
        config = model_config(task_config({"preset": "openvla-libero"}), item)
        model = {"recipe": item, "device": "cuda", "checkpoint": str(tmp_path / "checkpoint")}
        prepared = jobs._execute(
            "unused",
            {"id": "adapter", "type": "adapter", "parameters": {}},
            {"model": model, "task": config},
            tmp_path,
        )["policy"]
        assert prepared["recipe"] == "smolvla-libero"
        captured = []

        def command(identity, node, args, message):
            captured.append(args)
            raise RuntimeError("Captured before native execution")

        monkeypatch.setattr(jobs, "_ensure_runtime", lambda *args: None)
        monkeypatch.setattr(jobs, "_assets", lambda *args: None)
        monkeypatch.setattr(jobs, "_command", command)
        rollout = {"id": "simulate", "type": "rollout", "parameters": {"steps": 400, "seeds": [0]}}
        with pytest.raises(RuntimeError, match="Captured"):
            jobs._execute("unused", rollout, {"task": config, "policy": prepared}, tmp_path)
        args = captured[0]
        assert args[args.index("--recipe") + 1] == "smolvla-libero"
        assert args[args.index("--revision") + 1] == "resolved-revision"
    finally:
        jobs.close()


def test_three_real_checkpoint_families_have_explicit_preprocessing_contracts():
    assert len({r["family"] for r in RECIPES}) >= 3
    original = task_config({"preset": "openvla-libero"})
    for recipe in (r for r in RECIPES if r["suite"].startswith("libero")):
        config = model_config(original, recipe)
        assert (config.task, config.robots, config.instruction) == (
            original.task,
            original.robots,
            original.instruction,
        )
        validate_pair(recipe, config)
        with pytest.raises(ValueError, match="requires"):
            validate_pair(recipe, task_config({"preset": "ur5e-lift"}))


def test_smolvla_cannot_silently_use_openvla_observation_preprocessing():
    recipe = next(r for r in RECIPES if r["architecture"] == "smolvla")
    with pytest.raises(ValueError, match="state_mode"):
        validate_pair(recipe, task_config({"preset": "openvla-libero"}))


def test_explicit_wrong_adapter_profile_is_rejected():
    graph = copy.deepcopy(next(t["graph"] for t in templates() if t["id"] == "smolvla-libero"))
    next(n for n in graph["nodes"] if n["type"] == "adapter")["parameters"]["profile"] = (
        "openvla-libero"
    )
    with pytest.raises(ValueError, match="profile"):
        validate_graph(graph)


def test_planner_can_run_without_initializing_a_simulator():
    graph = {
        "schema": "robogogogo-workflow-v1",
        "name": "Plan only",
        "nodes": [
            {"id": "goal", "type": "goal", "parameters": {"text": "Pick up the bowl"}},
            {"id": "plan", "type": "planner", "parameters": {"provider": "manual", "budget": 20}},
        ],
        "edges": [
            {"source": "goal", "source_port": "goal", "target": "plan", "target_port": "goal"}
        ],
    }
    graph, order = validate_graph(graph)
    assert order == ["goal", "plan"]


def test_explicit_transfer_allows_a_declared_second_backend_but_not_silent_pairing():
    recipe = next(r for r in RECIPES if r["architecture"] == "smolvla")
    original = task_config({"preset": "panda-transfer"})
    config = model_config(original, recipe, experimental_transfer=True)
    with pytest.raises(ValueError, match="requires"):
        validate_pair(recipe, config)
    validate_pair({**recipe, "experimental_transfer": True}, config)
    graph = next(t["graph"] for t in templates() if t["id"] == "smolvla-transfer")
    validate_graph(graph)
    assert config.kwargs["policy_profile"] == "libero-osc"


def test_eef_state_uses_semantic_pose_and_fingers_not_an_arbitrary_vector():
    import numpy as np

    from robogogogo.workbench.contracts import eef_state

    raw = {
        "robot0_eef_pos": [1, 2, 3],
        "robot0_eef_quat": [0, 0, 0, 1],
        "robot0_gripper_qpos": [0.02, 0.03],
    }
    np.testing.assert_allclose(eef_state(raw), [1, 2, 3, 0, 0, 0, 0.02, 0.03])
    raw["robot0_gripper_qpos"] = [0.1]
    with pytest.raises(ValueError, match="Panda"):
        eef_state(raw)


def test_local_checkpoint_parent_directory_is_rejected_during_graph_preflight(tmp_path):
    graph = copy.deepcopy(next(t["graph"] for t in templates() if t["id"] == "smolvla-libero"))
    model = next(n for n in graph["nodes"] if n["type"] == "model")
    model["parameters"]["local_path"] = str(tmp_path)
    with pytest.raises(ValueError, match="snapshot directory containing config.json"):
        validate_graph(graph)
    (tmp_path / "config.json").write_text(json.dumps({"type": "pi05"}))
    with pytest.raises(ValueError, match="architecture"):
        validate_graph(graph)
    (tmp_path / "config.json").write_text(json.dumps({"type": "smolvla"}))
    with pytest.raises(ValueError, match="model.safetensors"):
        validate_graph(graph)
    # Layout validation does not load tensors; the model runtime validates their contents.
    for name in ("model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"):
        (tmp_path / name).write_text(json.dumps({"steps": []}) if name.endswith(".json") else "{}")
    validate_graph(graph)
