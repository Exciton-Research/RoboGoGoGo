"""Policy import, curation and diagnosis must preserve native evidence and contracts."""

import copy
import json
import time
from dataclasses import replace

import numpy as np
import pytest
from test_workbench import observation, spec

from robogogogo.workbench.contracts import Observation, StepResult
from robogogogo.workbench.diagnostics import analyze_episode
from robogogogo.workbench.episodes import Episode, EpisodeWriter
from robogogogo.workbench.evaluation import evaluation_scope
from robogogogo.workbench.workflows.graph import templates, validate_graph
from robogogogo.workbench.workflows.jobs import JobManager, task_runtime
from robogogogo.workbench.workflows.policy_imports import PolicyImports, inspect_checkpoint
from robogogogo.workbench.workflows.selections import Selections


def checkpoint(tmp_path, *, action_dimensions=3):
    folder = tmp_path / "checkpoint"
    folder.mkdir()
    (folder / "config.json").write_text(
        json.dumps(
            dict(
                type="act",
                input_features={
                    "observation.state": {"shape": [4]},
                    "observation.images.camera_0": {"shape": [3, 8, 12]},
                },
                output_features={"action": {"shape": [action_dimensions]}},
            )
        )
    )
    for name in ("model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"):
        (folder / name).write_text(json.dumps({"steps": []}) if name.endswith(".json") else "{}")
    from robogogogo.workbench.lerobot_export import dataset_contract

    return dict(
        source="local",
        checkpoint=str(folder),
        profile="lerobot-contract",
        device="cpu",
        contract=dict(
            dataset_contract=dataset_contract(spec()), camera_keys={"head/left": "camera_0"}
        ),
    )


def wait(jobs, identity):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        value = jobs.get(identity)
        if value["status"] not in ("queued", "running"):
            return value
        time.sleep(0.03)
    pytest.fail("Sample job did not finish")


def test_checkpoint_metadata_checks_camera_action_and_saved_normalization(tmp_path):
    value = checkpoint(tmp_path)
    result = inspect_checkpoint(value)
    assert result["architecture"] == "act" and result["status"] == "unverified"
    bad = copy.deepcopy(value)
    bad["contract"]["dataset_contract"]["camera_shapes"]["head/left"] = [12, 8, 3]
    with pytest.raises(ValueError, match="inputs differ"):
        inspect_checkpoint(bad)
    bad = copy.deepcopy(value)
    bad["contract"]["dataset_contract"]["action_names"].append("extra")
    with pytest.raises(ValueError, match="action dimensions"):
        inspect_checkpoint(bad)
    (tmp_path / "checkpoint/policy_postprocessor.json").unlink()
    with pytest.raises(ValueError, match="postprocessor"):
        inspect_checkpoint(value)


def test_remote_inspection_pins_config_fetch_and_does_not_download_weights(monkeypatch):
    from robogogogo.workbench.workflows import policy_imports

    urls = []
    commit = "a" * 40

    def fetch(url):
        urls.append(url)
        if "/api/models/" in url:
            return dict(
                sha=commit,
                siblings=[
                    {"rfilename": name}
                    for name in (
                        "config.json",
                        "model.safetensors",
                        "policy_preprocessor.json",
                        "policy_postprocessor.json",
                    )
                ],
            )
        if url.endswith("processor.json"):
            return {"steps": []}
        return dict(type="smolvla")

    monkeypatch.setattr(policy_imports, "read_json_url", fetch)
    result = inspect_checkpoint(
        dict(source="huggingface", checkpoint="someone/model", profile="smolvla-libero")
    )
    assert result["revision"] == commit
    assert urls[1].endswith(f"/{commit}/config.json")
    assert len(urls) == 4 and result["status"] == "unverified"
    assert not any(url.endswith(".safetensors") for url in urls)


def test_portable_import_preserves_contract_and_checkpoint_revision(tmp_path, monkeypatch):
    from robogogogo.workbench.workflows import policy_imports

    value = checkpoint(tmp_path)
    metadata = inspect_checkpoint(value)
    monkeypatch.setattr(policy_imports, "inspect_checkpoint", lambda _: metadata)
    value["environment"] = {"preset": "ur5e-lift"}
    saved = PolicyImports(tmp_path).create(value)
    assert PolicyImports(tmp_path).get(saved["id"]) == saved
    graph, _ = validate_graph(saved["graph"])
    policy = next(n for n in graph["nodes"] if n["type"] == "policy")
    assert policy["parameters"]["contract"] == value["contract"]
    assert "dataset" not in policy["parameters"]
    with pytest.raises(KeyError):
        PolicyImports(tmp_path).get("../outside")


def test_curation_pins_registered_episodes_and_detects_source_mutation(tmp_path):
    jobs = JobManager(tmp_path / "jobs")
    try:
        job = wait(
            jobs, jobs.submit(next(t["graph"] for t in templates() if t["id"] == "sample"))["id"]
        )
        artifact = next(
            a for node in job["nodes"].values() for a in node["artifacts"] if a["kind"] == "episode"
        )
        choices = Selections(jobs)
        selection = choices.create(
            dict(
                name="Keep useful failure",
                episodes=[dict(job=job["id"], path=artifact["path"], note="Inspect approach")],
            )
        )
        assert (
            selection["episodes"][0]["sha256"]
            and selection["episodes"][0]["note"] == "Inspect approach"
        )
        assert choices.paths(selection["id"])
        graph = choices.export_graph(selection["id"])
        assert any(n["type"] == "goal" for n in graph["nodes"])
        with pytest.raises(ValueError, match="registered"):
            choices.create(
                dict(
                    name="No arbitrary files", episodes=[dict(job=job["id"], path="../outside.zip")]
                )
            )
        path = choices.paths(selection["id"])[0]
        with path.open("ab") as stream:
            stream.write(b"changed")
        with pytest.raises(ValueError, match="changed since"):
            choices.paths(selection["id"])
    finally:
        jobs.close()


def make_diagnostic_episode(tmp_path, *, absolute=False, moving=False, grasp=False):
    contract = replace(
        spec(),
        state_names=("eef_position_x", "eef_position_y", "clock", "previous_action"),
        action_semantics={
            "representation": "absolute joint position" if absolute else "delta position"
        },
    )
    writer = EpisodeWriter(
        tmp_path, contract, observation(contract, 0), seed=0, policy={"name": "zero"}
    )
    try:
        for i in range(3):
            obs = observation(contract, i + 1)
            state = np.array([0.1 * (i + 1) if moving else 0, 0, i + 1, i + 1], np.float32)
            obs = Observation(state, obs.images, obs.timestamp)
            writer.append(
                np.zeros(3),
                StepResult(
                    obs,
                    0,
                    False,
                    i == 2,
                    False,
                    diagnostics={"is_grasped": i == 1} if grasp else {},
                ),
            )
        path = tmp_path / "episode.zip"
        writer.save(path, end_reason="budget")
    finally:
        writer.close()
    return Episode(path)


def test_diagnosis_does_not_confuse_clocks_commands_or_absolute_targets_with_motion(tmp_path):
    episode = make_diagnostic_episode(tmp_path, absolute=True)
    findings = {r["category"] for r in analyze_episode(episode)["findings"]}
    assert "low_robot_motion" in findings and "near_zero_commands" not in findings
    assert "native_target_not_reached" in findings and "grasp_unmeasured" in findings


def test_native_grasp_events_remain_diagnostic_and_link_to_valid_replay_frames(tmp_path):
    episode = make_diagnostic_episode(tmp_path, moving=True, grasp=True)
    result = analyze_episode(episode)
    assert "is_grasped" not in episode.spec.state_names
    assert [row["frame"] for row in result["findings"] if row["category"] == "grasp_detected"] == [
        2
    ]
    assert [row["frame"] for row in result["findings"] if row["category"] == "grasp_released"] == [
        3
    ]
    assert all(
        row["frame"] is None or 0 <= row["frame"] <= episode.steps for row in result["findings"]
    )


def test_xarm_template_keeps_cpu_numeric_goal_and_native_runtime_separate_from_vlas():
    from robogogogo.workbench.workflows.graph import task_config

    graph = next(t["graph"] for t in templates() if t["id"] == "ufactory-ddpg-reach")
    validate_graph(graph)
    assert next(n for n in graph["nodes"] if n["type"] == "model")["parameters"]["device"] == "cpu"
    assert task_runtime(task_config({"preset": "ufactory-xarm6-reach"})) == "ufactory"
    scope = evaluation_scope(runtime={"uses_instruction": False, "uses_numeric_goal": True})
    assert scope["purpose"] == "numeric_goal"


def test_state_checkpoint_is_not_mislabeled_as_a_motion_baseline():
    scope = evaluation_scope(
        runtime={"uses_instruction": False, "state_policy": True},
        instruction="Place cube",
        native_instruction="Place cube",
    )
    assert scope["purpose"] == "state_policy" and "does not establish language" in scope["label"]


def test_selection_rejects_different_native_camera_or_action_contracts(tmp_path):
    jobs = JobManager(tmp_path / "jobs")
    try:
        rows = []
        for template in ("sample", "vla-demo"):
            job = wait(
                jobs,
                jobs.submit(next(t["graph"] for t in templates() if t["id"] == template))["id"],
            )
            artifact = next(
                a for n in job["nodes"].values() for a in n["artifacts"] if a["kind"] == "episode"
            )
            rows.append(dict(job=job["id"], path=artifact["path"]))
        with pytest.raises(ValueError, match="different robot"):
            Selections(jobs).create(dict(name="Never coerce", episodes=rows))
    finally:
        jobs.close()


def test_data_loop_api_exports_only_registered_recordings_and_immutable_policy_snapshots(
    tmp_path, monkeypatch
):
    from fastapi.testclient import TestClient

    from robogogogo.workbench.workflows import policy_imports
    from robogogogo.workbench.workflows.api import create_app

    value = checkpoint(tmp_path)
    metadata = inspect_checkpoint(value)
    monkeypatch.setattr(policy_imports, "inspect_checkpoint", lambda _: metadata)
    with TestClient(create_app(workspace=tmp_path / "workspace/jobs")) as client:
        job = client.post(
            "/api/workbench/jobs", json=next(t["graph"] for t in templates() if t["id"] == "sample")
        ).json()
        jobs = client.app.state.jobs
        job = wait(jobs, job["id"])
        recording = client.get(f"/api/workbench/jobs/{job['id']}/recordings").json()[0]
        selection = client.post(
            "/api/workbench/selections",
            json=dict(name="API curation", episodes=[dict(job=job["id"], path=recording["path"])]),
        )
        assert selection.status_code == 201
        selection = selection.json()
        assert client.get(f"/api/workbench/selections/{selection['id']}").json() == selection
        assert (
            client.get(
                f"/api/workbench/jobs/{job['id']}/diagnostics", params={"path": recording["path"]}
            ).json()["schema"]
            == "robogogogo-diagnostics-v1"
        )
        assert (
            client.get(
                f"/api/workbench/jobs/{job['id']}/diagnostics", params={"path": "../outside.zip"}
            ).status_code
            == 404
        )
        imported = client.post(
            "/api/workbench/policies/import",
            json={**value, "environment": {"preset": "ur5e-lift"}, "selection": selection["id"]},
        )
        assert imported.status_code == 200
        imported = imported.json()
        assert client.get(f"/api/workbench/policies/{imported['id']}").json() == imported
        retest = client.get(f"/api/workbench/policies/{imported['id']}/retest")
        assert retest.status_code == 200
        retest = retest.json()
        assert retest["steps"] == 400 and retest["seeds"] == [0, 1]
        assert [p["id"] for p in retest["policies"]] == ["zero-control", "updated-checkpoint"]
        assert not any(
            n["type"] == "sample" for p in retest["policies"] for n in p["graph"]["nodes"]
        )


def test_missing_saved_normalization_state_is_rejected_before_loading_weights(tmp_path):
    value = checkpoint(tmp_path)
    folder = tmp_path / "checkpoint"
    processor = {
        "steps": [
            {"registry_name": "normalizer_processor", "state_file": "policy_stats.safetensors"}
        ]
    }
    (folder / "policy_preprocessor.json").write_text(json.dumps(processor))
    with pytest.raises(ValueError, match="missing processor state file policy_stats"):
        inspect_checkpoint(value)
    (folder / "policy_stats.safetensors").write_bytes(b"not loaded during metadata inspection")
    assert inspect_checkpoint(value)["processor_state_files"] == ["policy_stats.safetensors"]


@pytest.mark.parametrize(
    "reference",
    ["../stats.safetensors", "/stats.safetensors", "C:\\stats.safetensors", "stats.pkl"],
)
def test_processor_state_reference_cannot_escape_checkpoint_or_load_pickles(tmp_path, reference):
    value = checkpoint(tmp_path)
    (tmp_path / "checkpoint/policy_preprocessor.json").write_text(
        json.dumps({"steps": [{"registry_name": "normalizer_processor", "state_file": reference}]})
    )
    with pytest.raises(ValueError, match="invalid processor state file"):
        inspect_checkpoint(value)


def test_nested_processor_state_is_included_in_local_checkpoint_identity(tmp_path):
    from robogogogo.workbench.checkpoint_files import (
        fingerprint_local_checkpoint,
        verify_local_checkpoint,
    )

    value = checkpoint(tmp_path)
    root = tmp_path / "checkpoint"
    (root / "stats").mkdir()
    state = root / "stats/normalizer.safetensors"
    state.write_bytes(b"aaaa")
    (root / "policy_preprocessor.json").write_text(
        json.dumps(
            {
                "steps": [
                    {
                        "registry_name": "normalizer_processor",
                        "state_file": "stats/normalizer.safetensors",
                    }
                ]
            }
        )
    )
    assert inspect_checkpoint(value)["processor_state_files"] == ["stats/normalizer.safetensors"]
    expected = fingerprint_local_checkpoint(root)
    verify_local_checkpoint(root, expected)
    state.write_bytes(b"bbbb")
    with pytest.raises(ValueError, match="changed after the source run"):
        verify_local_checkpoint(root, expected)


def retest_source(tmp_path, monkeypatch, *, local):
    from types import SimpleNamespace

    from robogogogo.workbench.checkpoint_files import fingerprint_local_checkpoint
    from robogogogo.workbench.workflows.graph import task_config
    from robogogogo.workbench.workflows.models import model_config, recipe

    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"type": "smolvla"}))
    (folder / "model.safetensors").write_bytes(b"aaaa")
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        (folder / name).write_text(json.dumps({"steps": []}))
    graph = copy.deepcopy(next(t["graph"] for t in templates() if t["id"] == "smolvla-libero"))
    node = next(n for n in graph["nodes"] if n["type"] == "model")
    node["parameters"].update(
        {"local_path": str(folder)}
        if local
        else {"repository": "someone/model", "revision": "main"}
    )
    jobid = "a" * 32
    root = tmp_path / "jobs"
    path = root / jobid / "model/model.json"
    path.parent.mkdir(parents=True)
    expected = fingerprint_local_checkpoint(folder)
    path.write_text(
        json.dumps(
            dict(
                checkpoint=str(folder),
                recipe=dict(repository="someone/model", revision="c" * 40),
                identity=dict(local_file_sha256=expected),
            )
        )
    )
    job = dict(
        id=jobid,
        graph=graph,
        nodes={
            "model": {
                "artifacts": [dict(kind="json", label="Model provenance", path="model/model.json")]
            }
        },
    )
    jobs = SimpleNamespace(root=root, get=lambda _: job)
    selections = Selections(jobs)
    identity = "b" * 32
    config = model_config(
        task_config({"preset": "libero-spatial"}), recipe({"recipe": "smolvla-libero"})
    ).to_dict()
    (selections.root / f"{identity}.json").write_text(
        json.dumps(
            dict(
                id=identity,
                episodes=[dict(job=jobid, instruction=config["instruction"])],
                environment=config,
            )
        )
    )
    monkeypatch.setattr(selections, "paths", lambda _: [])
    return selections, identity, folder, expected, graph


def test_retest_freezes_actual_hub_commit_instead_of_reusing_moving_main(tmp_path, monkeypatch):
    selections, identity, _, _, graph = retest_source(tmp_path, monkeypatch, local=False)
    result = selections.retest(identity, {"graph": graph})
    params = next(n for n in result["policies"][0]["graph"]["nodes"] if n["type"] == "model")[
        "parameters"
    ]
    assert params["repository"] == "someone/model" and params["revision"] == "c" * 40
    assert (
        next(n for n in graph["nodes"] if n["type"] == "model")["parameters"]["revision"] == "main"
    )


def test_retest_pins_local_files_and_rejects_same_size_weight_replacement(tmp_path, monkeypatch):
    selections, identity, folder, expected, graph = retest_source(tmp_path, monkeypatch, local=True)
    result = selections.retest(identity, {"graph": graph})
    params = next(n for n in result["policies"][0]["graph"]["nodes"] if n["type"] == "model")[
        "parameters"
    ]
    assert params["expected_local_file_sha256"] == expected
    (folder / "model.safetensors").write_bytes(b"bbbb")
    with pytest.raises(ValueError, match="changed after the source run"):
        selections.retest(identity, {"graph": graph})


def test_model_worker_keeps_fingerprint_guard_until_execution(tmp_path, monkeypatch):
    from robogogogo.workbench.checkpoint_files import fingerprint_local_checkpoint
    from robogogogo.workbench.workflows import model_download
    from robogogogo.workbench.workflows.models import recipe

    checkpoint(tmp_path)
    folder = tmp_path / "checkpoint"
    (folder / "config.json").write_text(json.dumps({"type": "smolvla"}))
    params = dict(
        recipe="smolvla-libero",
        local_path=str(folder),
        expected_local_file_sha256=fingerprint_local_checkpoint(folder),
    )
    assert recipe(params)["expected_local_file_sha256"]
    (folder / "model.safetensors").write_bytes(b"replaced after draft validation")
    arguments = tmp_path / "parameters.json"
    arguments.write_text(json.dumps(params))
    import sys

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "model_download",
            "--parameters",
            str(arguments),
            "--cache",
            str(tmp_path / "cache"),
            "--output",
            str(tmp_path / "out.json"),
        ],
    )
    monkeypatch.setattr(model_download, "download", lambda *args: folder)
    with pytest.raises(ValueError, match="changed after the source run"):
        model_download.main()
    assert not (tmp_path / "out.json").exists()
