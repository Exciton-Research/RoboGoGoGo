import copy
import hashlib
import io
import json
import time

import pytest
from fastapi.testclient import TestClient

from robogogogo.workbench.workflows import model_releases as releases
from robogogogo.workbench.workflows.api import create_app
from robogogogo.workbench.workflows.graph import validate_graph


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / "bundle"
    root.mkdir()
    definition = {
        "env_metadata": {"env_kwargs": {"robots": ["Panda"], "control_freq": 20}},
        "instruction": "Lift the cube.",
        "observation_modalities": {"rgb": []},
    }
    (root / "environment.json").write_text(json.dumps(definition))
    (root / "model.safetensors").write_bytes(b"fake tensors for downloader test")
    versions = {"robomimic": "0.5.0", "robosuite": "1.5.1", "mujoco": "3.3.7"}
    descriptor = {
        "format": "robomimic-safetensors",
        "checkpoint": "model.safetensors",
        "checkpoint_sha256": releases.digest(root / "model.safetensors"),
        "environment": "environment.json",
        "environment_sha256": releases.digest(root / "environment.json"),
    }
    content = {
        "README.md": "Model card",
        "LICENSE": "Apache-2.0",
        "provenance.json": {},
        "results/evaluation.json": {"evidence_kind": "unknown"},
        "external-checkpoint.json": descriptor,
        "workbench.json": {
            "status": "supported",
            "adapter": "robomimic",
            "runtime_versions": versions,
            "environment": "environment.json",
            "environment_sha256": descriptor["environment_sha256"],
        },
    }
    for name, value in content.items():
        file = root / name
        file.parent.mkdir(exist_ok=True)
        file.write_text(value if isinstance(value, str) else json.dumps(value))
    manifest = {
        "schema": releases.SCHEMA,
        "model_id": "test-lift",
        "version": "0.1.0",
        "backend": "robomimic",
        "license": "apache-2.0",
        "files": {
            p.relative_to(root).as_posix(): {
                "bytes": p.stat().st_size,
                "sha256": releases.digest(p),
            }
            for p in root.rglob("*")
            if p.is_file()
        },
    }
    (root / "release.json").write_text(json.dumps(manifest))
    return root


def local_value(bundle):
    return {"source": "local", "checkpoint": str(bundle)}


def test_local_release_builds_download_and_bound_native_workflows(bundle, tmp_path):
    result = releases.build_import(tmp_path / "workspace", local_value(bundle))
    assert result["release"]["supported"]
    for graph in (result["graph"], result["download_graph"]):
        validate_graph(graph)
    assert result["graph"]["nodes"][3]["parameters"]["steps"] == 400
    parameters = result["download_graph"]["nodes"][0]["parameters"]
    target = releases.fetch_release(tmp_path / "workspace", parameters)
    assert target != bundle
    assert releases.digest(target / "model.safetensors") == releases.digest(
        bundle / "model.safetensors"
    )
    (bundle / "model.safetensors").write_bytes(b"changed original")
    # A downloaded, verified copy survives changes to the original source folder.
    assert releases.fetch_release(tmp_path / "workspace", parameters) == target
    (target / "model.safetensors").write_bytes(b"changed cache")
    with pytest.raises(ValueError, match="checksum"):
        releases.fetch_release(tmp_path / "workspace", parameters)


def test_hub_download_pins_commit_and_rejects_corrupt_weights(bundle, tmp_path, monkeypatch):
    commit = "a" * 40
    calls = []
    info = {
        "sha": commit,
        "siblings": [
            {"rfilename": p.relative_to(bundle).as_posix(), "size": p.stat().st_size}
            for p in bundle.rglob("*")
            if p.is_file()
        ],
    }
    monkeypatch.setattr(releases, "read_json_url", lambda url: info)

    def open_file(url, **kwargs):
        assert f"/resolve/{commit}/" in url
        name = url.split(f"/resolve/{commit}/")[1]
        calls.append(name)
        return io.BytesIO((bundle / name).read_bytes())

    monkeypatch.setattr(releases.urllib.request, "urlopen", open_file)
    value = {"source": "huggingface", "checkpoint": "example/model", "revision": "main"}
    inspected = releases.inspect_release(value)
    assert "model.safetensors" not in calls
    assert inspected["revision"] == commit
    parameters = {**value, "revision": commit, "release_sha256": inspected["release_sha256"]}
    target = releases.fetch_release(tmp_path / "good", parameters)
    releases.verify(target)
    (bundle / "model.safetensors").write_bytes(b"x" * (bundle / "model.safetensors").stat().st_size)
    with pytest.raises(ValueError, match="checksum"):
        releases.fetch_release(tmp_path / "bad", parameters)
    assert not releases.cache_folder(tmp_path / "bad", parameters).exists()


def test_release_budget_and_code_inventory_are_rejected(bundle, tmp_path):
    with pytest.raises(ValueError, match="budget"):
        releases.inspect_release({**local_value(bundle), "max_gb": 1e-12})
    manifest = json.loads((bundle / "release.json").read_text())
    for name in ("../escape.json", "/absolute.json", "code.py", ".cache/secret.json"):
        changed = copy.deepcopy(manifest)
        changed["files"][name] = {"bytes": 0, "sha256": hashlib.sha256(b"").hexdigest()}
        with pytest.raises(ValueError, match="data-only"):
            releases.inventory(changed)


def test_unpaired_release_can_be_downloaded_without_fabricating_workflow(bundle, tmp_path):
    binding = bundle / "workbench.json"
    binding.write_text(json.dumps({"status": "unpaired", "reason": "No SO-100 simulator mapping"}))
    manifest = json.loads((bundle / "release.json").read_text())
    manifest["files"]["workbench.json"] = {
        "bytes": binding.stat().st_size,
        "sha256": releases.digest(binding),
    }
    (bundle / "release.json").write_text(json.dumps(manifest))
    result = releases.build_import(tmp_path, local_value(bundle))
    assert result["graph"] is None and not result["release"]["supported"]
    validate_graph(result["download_graph"])


def test_api_download_job_and_persistent_library(bundle, tmp_path):
    workspace = tmp_path / "app/jobs"
    with TestClient(create_app(workspace=workspace)) as client:
        response = client.post("/api/workbench/releases/import", json=local_value(bundle))
        assert response.status_code == 200, response.text
        entry = response.json()
        submitted = client.post("/api/workbench/jobs", json=entry["download_graph"])
        assert submitted.status_code == 202, submitted.text
        identity = submitted.json()["id"]
        for _ in range(200):
            job = client.get(f"/api/workbench/jobs/{identity}").json()
            if job["status"] not in ("queued", "running"):
                break
            time.sleep(0.05)
        assert job["status"] == "succeeded", job.get("error")
        assert client.get("/api/workbench/releases").json()[0]["downloaded"]
        assert (
            client.get(f"/api/workbench/policies/{entry['id']}").json()["graph"] == entry["graph"]
        )
    with TestClient(create_app(workspace=workspace)) as client:
        assert client.get("/api/workbench/releases").json()[0]["downloaded"]
