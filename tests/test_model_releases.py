import copy
import hashlib
import io
import json
import subprocess
import sys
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


def replace_metadata(bundle, name, value):
    file = bundle / name
    file.write_text(json.dumps(value))
    manifest = json.loads((bundle / "release.json").read_text())
    manifest["files"][name] = {"bytes": file.stat().st_size, "sha256": releases.digest(file)}
    (bundle / "release.json").write_text(json.dumps(manifest))


@pytest.mark.parametrize("kind", ["workflow", "environment", "policy"])
def test_sdk_authoring_transfers_into_fresh_workbench(bundle, tmp_path, kind):
    from robogogogo_sdk.builders import from_release

    from robogogogo.packages.compiler import compile_workflow, document, materialize
    from robogogogo.packages.store import PackageStore

    original = releases.digest(bundle / "release.json")
    output = tmp_path / "authored"
    from_release(bundle, output, identity="example/model", kind=kind)
    first = PackageStore(tmp_path / "one")
    installed = first.install(output)
    archive = first.export(installed["sha256"], tmp_path / "transfer.zip")
    moved = PackageStore(tmp_path / "two")
    assert moved.install(archive) == installed
    resolved = materialize(moved, installed, document(moved, installed))
    root = moved.path(installed["sha256"])
    if kind == "workflow":
        graph = compile_workflow(moved, installed)
        assert graph["nodes"][2]["parameters"]["checkpoint"] == str(root / "release")
        assert graph["nodes"][3]["parameters"] == {"steps": 400, "seeds": [200000]}
    elif kind == "environment":
        assert resolved["presets"][0]["config"]["kwargs"]["definition"] == str(
            root / "release/environment.json"
        )
    else:
        assert resolved["policy"]["checkpoint"] == str(root / "release")
    assert releases.digest(root / "release/release.json") == original
    assert releases.digest(bundle / "release.json") == original
    assert str(tmp_path) not in (output / "entry.json").read_text()
    assert (root / "release/LICENSE").read_bytes() == (bundle / "LICENSE").read_bytes()


def test_sdk_evaluation_retains_recorded_protocol_and_cleans_failed_exports(bundle, tmp_path):
    from robogogogo_sdk.builders import from_release

    replace_metadata(
        bundle,
        "results/evaluation.json",
        {
            "evidence_kind": "simulation",
            "protocol": {"seeds": [7, 11], "step_cap": 37},
        },
    )
    output = tmp_path / "evaluation-package"
    from_release(bundle, output, identity="example/evaluation", evaluation=True)
    graph = json.loads((output / "entry.json").read_text())
    assert graph["nodes"][3]["parameters"] == {"steps": 37, "seeds": [7, 11]}
    config = graph["nodes"][0]["parameters"]["config"]
    assert config["max_steps"] == config["kwargs"]["max_steps"] == 37
    validate_graph(graph)
    with pytest.raises(ValueError, match="manifest"):
        from_release(bundle, tmp_path / "invalid", identity="invalid")
    assert not (tmp_path / "invalid").exists()
    assert not list(tmp_path.glob(".package-*"))
    for protocol in (
        {"seeds": [7, 7], "step_cap": 37},
        {"seeds": list(range(33)), "step_cap": 37},
        {"seeds": [2**32], "step_cap": 37},
        {"seeds": [7], "step_cap": True},
    ):
        replace_metadata(
            bundle, "results/evaluation.json", {"evidence_kind": "simulation", "protocol": protocol}
        )
        with pytest.raises(ValueError, match="protocol"):
            from_release(bundle, tmp_path / "invalid", identity="example/test", evaluation=True)
        assert not (tmp_path / "invalid").exists()


def test_sdk_exports_without_importing_application_or_training_framework(bundle, tmp_path):
    script = """
import sys
from robogogogo_sdk.builders import from_release
from_release(sys.argv[1], sys.argv[2], identity='example/independent')
assert not {'robogogogo', 'robopolicy', 'fastapi', 'numpy', 'torch', 'gymnasium', 'jax'} & sys.modules.keys()
"""
    subprocess.run(
        [sys.executable, "-c", script, str(bundle), str(tmp_path / "independent")], check=True
    )


def test_release_conversion_rejects_unpaired_tampered_and_nested_outputs(bundle, tmp_path):
    from robogogogo_sdk.builders import from_release

    with pytest.raises(ValueError, match="outside"):
        from_release(bundle, bundle / "nested", identity="example/model")
    assert not (bundle / "nested").exists()
    replace_metadata(bundle, "workbench.json", {"status": "unpaired"})
    output = tmp_path / "invalid"
    with pytest.raises(ValueError, match="binding"):
        from_release(bundle, output, identity="example/model")
    assert not output.exists()
    (bundle / "model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        from_release(bundle, output, identity="example/model")
    assert not output.exists()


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
        deadline = time.monotonic() + 60
        while True:
            job = client.get(f"/api/workbench/jobs/{identity}").json()
            if job["status"] not in ("queued", "running") or time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        assert job["status"] == "succeeded", job.get("error")
        assert client.get("/api/workbench/releases").json()[0]["downloaded"]
        assert (
            client.get(f"/api/workbench/policies/{entry['id']}").json()["graph"] == entry["graph"]
        )
    with TestClient(create_app(workspace=workspace)) as client:
        assert client.get("/api/workbench/releases").json()[0]["downloaded"]
