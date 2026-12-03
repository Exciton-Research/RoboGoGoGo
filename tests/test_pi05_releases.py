"""Portable PI05 releases retain explicit LIBERO semantics and independent runtimes."""

import copy
import json
import subprocess
import sys

import pytest
from robogogogo_sdk.builders import from_release
from robogogogo_sdk.libero_profiles import (
    DATASET,
    MODEL_RUNTIME,
    PROFILE,
    definition,
    validate_policy,
)
from robogogogo_sdk.model_releases import digest, supported_binding, verify, workflow_graph


def policy_config():
    return {
        "type": "pi05",
        "n_action_steps": 10,
        "normalization_mapping": {"STATE": "MEAN_STD", "ACTION": "MEAN_STD", "VISUAL": "IDENTITY"},
        "input_features": {
            "observation.state": {"type": "STATE", "shape": [8]},
            "observation.images.image": {"type": "VISUAL", "shape": [3, 256, 256]},
            "observation.images.image2": {"type": "VISUAL", "shape": [3, 256, 256]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [7]}},
    }


@pytest.fixture
def pi05_release(tmp_path):
    root = tmp_path / "pi05-release"
    root.mkdir()
    config = policy_config()
    source = {
        **DATASET,
        "features": {
            "observation.state": {"shape": [8]},
            "action": {"shape": [7]},
            "observation.images.image": {"shape": [256, 256, 3]},
            "observation.images.image2": {"shape": [256, 256, 3]},
        },
    }
    values = {
        "README.md": "Synthetic PI05 contract fixture; no task-performance claim",
        "LICENSE": "Gemma terms fixture",
        "NOTICE.txt": "Gemma notice fixture",
        "config.json": config,
        "environment.json": definition(source, config),
        "policy_preprocessor.json": {"steps": []},
        "policy_postprocessor.json": {"steps": []},
        "model.safetensors": "fixture tensors",
        "assets/tokenizer/tokenizer.json": {"model": {"type": "BPE", "vocab": {}, "merges": []}},
        "provenance.json": {"training_seed": 0, "language_conditioned": True},
        "results/evaluation.json": {
            "evidence_kind": "offline",
            "metrics": {"physical_success_rate": None},
        },
    }
    for name, value in values.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value if isinstance(value, str) else json.dumps(value))
    env_hash = digest(root / "environment.json")
    descriptor = {
        "format": "lerobot-pretrained",
        "policy_type": "pi05",
        "checkpoint": ".",
        "files": {"model.safetensors": digest(root / "model.safetensors")},
        "environment": "environment.json",
        "environment_sha256": env_hash,
        "model_assets": {
            "path": "assets/tokenizer",
            "source": {
                "downloaded_files": {
                    "tokenizer.json": digest(root / "assets/tokenizer/tokenizer.json")
                }
            },
        },
    }
    binding = {
        "status": "supported",
        "adapter": "lerobot-libero",
        "profile": PROFILE,
        "minimum_robogogogo": "0.21.0",
        "runtime_versions": MODEL_RUNTIME,
        "environment": "environment.json",
        "environment_sha256": env_hash,
    }
    for name, value in [("external-checkpoint.json", descriptor), ("workbench.json", binding)]:
        (root / name).write_text(json.dumps(value))
    manifest = {
        "schema": "robopolicy-model-release-v1",
        "model_id": "test-pi05",
        "version": "0.1.0",
        "license": "gemma",
        "files": {
            str(p.relative_to(root)): {"sha256": digest(p), "bytes": p.stat().st_size}
            for p in root.rglob("*")
            if p.is_file()
        },
    }
    (root / "release.json").write_text(json.dumps(manifest))
    return root


def test_pi05_binding_requires_supported_app_and_exact_artifact_identity(pi05_release):
    manifest = verify(pi05_release)
    binding = json.loads((pi05_release / "workbench.json").read_text())
    descriptor = json.loads((pi05_release / "external-checkpoint.json").read_text())
    assert not supported_binding(binding, descriptor, manifest["files"], platform_version="0.20.0")
    assert supported_binding(binding, descriptor, manifest["files"], platform_version="0.21.0")
    bad = copy.deepcopy(descriptor)
    bad["model_assets"]["source"]["downloaded_files"]["tokenizer.json"] = "0" * 64
    with pytest.raises(ValueError, match="tokenizer differs"):
        supported_binding(binding, bad, manifest["files"], platform_version="0.21.0")
    bad = copy.deepcopy(binding)
    bad["environment_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="binding differs"):
        supported_binding(bad, descriptor, manifest["files"], platform_version="0.21.0")
    bad = copy.deepcopy(binding)
    bad["runtime_versions"] = {**MODEL_RUNTIME, "torch": "2.7.1"}
    assert not supported_binding(bad, descriptor, manifest["files"], platform_version="0.21.0")


def test_pi05_package_survives_transfer_without_training_or_simulator_imports(
    pi05_release, tmp_path, monkeypatch
):
    source_digest = digest(pi05_release / "release.json")
    output = tmp_path / "package"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from robogogogo_sdk.builders import from_release; import sys; from_release(sys.argv[1],sys.argv[2],identity='example/pi05'); assert not {'torch','robopolicy','robogogogo','mujoco','jax'} & sys.modules.keys()",
            str(pi05_release),
            str(output),
        ],
        check=True,
    )
    from robogogogo.packages.compiler import compile_workflow
    from robogogogo.packages.store import PackageStore

    monkeypatch.setattr("robogogogo.packages.store.version", lambda name: "0.21.0")
    store = PackageStore(tmp_path / "consumer")
    installed = store.install(output)
    graph = compile_workflow(store, installed)
    task = next(n["parameters"]["config"] for n in graph["nodes"] if n["type"] == "task")
    assert task["backend"] == "libero" and task["kwargs"]["state_mode"] == "eef"
    assert task["camera_size"] == [256, 256] and task["control_hz"] == 20
    assert next(n["parameters"] for n in graph["nodes"] if n["type"] == "rollout") == {
        "steps": 280,
        "seeds": [200000],
    }
    assert (
        installed["manifest"]["license"] == "gemma"
        if "manifest" in installed
        else installed["license"] == "gemma"
    )
    assert digest(pi05_release / "release.json") == source_digest
    with pytest.raises(ValueError, match="bounded simulation protocol"):
        from_release(pi05_release, tmp_path / "invalid", identity="example/pi05", evaluation=True)


@pytest.mark.parametrize(
    "change", ["state", "camera", "actions", "normalization", "relative", "chunk"]
)
def test_pi05_binding_cannot_be_inferred_from_vector_dimensions(change):
    config = policy_config()
    if change == "state":
        config["input_features"]["observation.state"]["shape"] = [9]
    elif change == "camera":
        config["input_features"]["observation.images.image"]["shape"] = [3, 128, 128]
    elif change == "actions":
        config["output_features"]["action"]["shape"] = [6]
    elif change == "normalization":
        config["normalization_mapping"]["ACTION"] = "QUANTILES"
    elif change == "relative":
        config["use_relative_actions"] = True
    else:
        config["n_action_steps"] = 50
    with pytest.raises(ValueError, match="observation/action profile"):
        validate_policy(config)


def test_pi05_workflow_rejects_changed_camera_or_controller_before_execution(pi05_release):
    inspected = {
        "model_id": "test-pi05",
        "binding": {"adapter": "lerobot-libero"},
        "definition": json.loads((pi05_release / "environment.json").read_text()),
    }
    inspected["definition"]["task_config"]["camera_size"] = [128, 128]
    with pytest.raises(ValueError, match="cameras, robot, state or controller"):
        workflow_graph(inspected, {}, "environment.json")


def test_pi05_runtime_is_separate_from_retained_vla_environments(tmp_path):
    from robogogogo.workbench.runtime_status import runtime_directory, runtime_python

    legacy = tmp_path / "environments/vla-lerobot/bin/python"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("preserved")
    assert (
        runtime_directory(tmp_path, "pi05-lerobot")
        == tmp_path / "environments/pi05-lerobot-torch214-cu132"
    )
    assert runtime_python(tmp_path, None, "pi05-lerobot") == (sys.executable, "application")
    assert legacy.read_text() == "preserved"
