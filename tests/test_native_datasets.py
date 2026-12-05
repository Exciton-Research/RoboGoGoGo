import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
from robogogogo_sdk.datasets import canonical_contract, contract_hash, validate_dataset_manifest
from test_workbench import spec, write_episode

from robogogogo.workbench.datasets import (
    export_dataset_bundle,
    file_hash,
    import_dataset_bundle,
    inspect_dataset,
)
from robogogogo.workbench.maniskill_backend import ManiSkillTeacherView


def dataset(root):
    root.mkdir()
    contract = canonical_contract(spec().to_dict())
    rows = []
    for split, seed in (("train", 0), ("validation", 100000)):
        path = write_episode(root, name=f"{split}.zip", seed=seed)
        rows.append(
            dict(
                path=path.name,
                sha256=file_hash(path),
                split=split,
                layout_seed=seed,
                steps=3,
                success=True,
                instruction=spec().config.instruction,
            )
        )
    value = dict(
        schema="robopolicy-dataset-v1",
        complete=True,
        camera="head/left",
        episodes=rows,
        contract=contract,
        contract_sha256=contract_hash(contract),
    )
    (root / "dataset.json").write_text(json.dumps(value))
    return value


def test_dataset_roundtrip_pins_every_episode_and_preserves_dimensions(tmp_path):
    value = dataset(tmp_path / "source")
    bundle = export_dataset_bundle(tmp_path / "source", tmp_path / "data.zip")
    result = import_dataset_bundle(bundle, tmp_path / "copy")
    assert result["verified"] and result["action_dimensions"] == 3
    assert result["splits"]["validation"]["successful"] == 1
    assert not result["goalbc_ready"]  # This fixture's images are smaller than 32 px.
    assert (tmp_path / "copy/dataset.json").read_bytes() == (
        tmp_path / "source/dataset.json"
    ).read_bytes()
    with pytest.raises(FileExistsError):
        import_dataset_bundle(bundle, tmp_path / "copy")
    (tmp_path / "copy/train.zip").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        inspect_dataset(tmp_path / "copy")
    value["episodes"][1]["layout_seed"] = 0
    with pytest.raises(ValueError, match="disjoint"):
        validate_dataset_manifest(value)


@pytest.mark.parametrize(
    "name", ["../escaped", "/escaped", "data/../../escaped", "bad\\name", "data//a"]
)
def test_bundle_rejects_unsafe_paths_without_installing_anything(tmp_path, name):
    bundle = tmp_path / "bad.zip"
    with zipfile.ZipFile(bundle, "w") as stream:
        stream.writestr(name, "bad")
    with pytest.raises(ValueError, match="relative"):
        import_dataset_bundle(bundle, tmp_path / "destination")
    assert not (tmp_path / "destination").exists()


def test_bundle_rejects_forged_outcome_and_extra_files(tmp_path):
    value = dataset(tmp_path / "source")
    value["episodes"][0]["success"] = False
    (tmp_path / "source/dataset.json").write_text(json.dumps(value))
    with pytest.raises(ValueError, match="outcome"):
        inspect_dataset(tmp_path / "source")
    dataset(tmp_path / "good")
    bundle = export_dataset_bundle(tmp_path / "good", tmp_path / "good.zip")
    with zipfile.ZipFile(bundle, "a") as stream:
        stream.writestr("run.py", "print('must never run')")
    with pytest.raises(ValueError, match="unlisted"):
        import_dataset_bundle(bundle, tmp_path / "destination")
    assert not (tmp_path / "destination").exists()


def test_teacher_view_reuses_reset_and_records_every_native_transition_once():
    received = []
    adapter = SimpleNamespace(
        env=SimpleNamespace(unwrapped=object()),
        steps=0,
        ended=False,
        spec=spec(),
        _reset_seed=7,
        _native_reset_result=({"native": 1}, {}),
    )

    def step(action):
        adapter.steps += 1
        adapter._native_step_result = ("raw", 1, False, False, {"success": False})
        return "portable"

    adapter.step = step
    view = ManiSkillTeacherView(adapter, lambda action, result: received.append((action, result)))
    with pytest.raises(RuntimeError, match="reset"):
        view.step(np.zeros(3))
    with pytest.raises(ValueError, match="seed"):
        view.reset(seed=8)
    assert view.reset(seed=7) == adapter._native_reset_result
    with pytest.raises(ValueError, match="seed"):
        view.reset(seed=7)
    assert view.step(np.zeros(3)) == adapter._native_step_result
    assert adapter.steps == len(received) == 1 and received[0][1] == "portable"
    with pytest.raises(ValueError, match="bounds"):
        view.step(np.ones(4))
    assert adapter.steps == 1


def test_dataset_http_import_retains_owned_data_after_restart_and_checks_origin(tmp_path):
    from fastapi.testclient import TestClient

    from robogogogo.workbench.workflows.api import create_app

    manifest = dataset(tmp_path / "source")
    manifest["name"] = "Pack a tray, then push the green block"
    (tmp_path / "source/dataset.json").write_text(json.dumps(manifest))
    bundle = export_dataset_bundle(tmp_path / "source", tmp_path / "data.zip").read_bytes()

    def app():
        return create_app(workspace=tmp_path / "workspace/jobs")

    with TestClient(app()) as client:
        assert client.post("/api/workbench/datasets/import", content=bundle).status_code == 415
        assert (
            client.post(
                "/api/workbench/datasets/import",
                content=bundle,
                headers={"content-type": "application/zip", "origin": "https://evil.example"},
            ).status_code
            == 403
        )
        response = client.post(
            "/api/workbench/datasets/import",
            content=bundle,
            headers={"content-type": "application/zip"},
        )
        assert response.status_code == 201, response.text
        value = response.json()
        assert value["name"] == manifest["name"]
        assert value["origin"] == "user-import" and value["inspection"]["episodes"] == 2
        report = client.get(f"/api/workbench/datasets/{value['id']}/report")
        assert report.status_code == 200 and "data:image/png;base64," in report.text
        assert client.get("/api/workbench/datasets/invalid/report").status_code == 404
        assert (
            client.post(
                "/api/workbench/datasets/import",
                content=b"not zip",
                headers={"content-type": "application/zip"},
            ).status_code
            == 400
        )
    with TestClient(app()) as client:
        assert client.get("/api/workbench/datasets").json()[0]["id"] == value["id"]


def test_long_composed_instructions_are_ready_for_new_goalbc_processors(tmp_path, monkeypatch):
    import sys
    from dataclasses import replace

    import test_workbench

    module = sys.modules[__name__]
    original = spec()
    contract = replace(
        original,
        config=replace(original.config, instruction="; ".join(["reach the red block"] * 8)),
        camera_shapes={"head/left": (32, 32, 3)},
    )
    monkeypatch.setattr(module, "spec", lambda: contract)
    monkeypatch.setattr(
        module,
        "write_episode",
        lambda directory, **kwargs: test_workbench.write_episode(directory, contract, **kwargs),
    )
    dataset(tmp_path / "long")
    assert inspect_dataset(tmp_path / "long")["goalbc_ready"]
