import json
import subprocess
import sys

import pytest
from jsonschema import Draft202012Validator
from robogogogo_sdk import data_formats, entry_schema
from robogogogo_sdk.packages import sha256, verify_package


def seal(root, *, kind="settings", identity="example/defaults", dependencies=None):
    manifest = {
        "schema": "robogogogo-package-v1",
        "id": identity,
        "version": "0.1.0",
        "kind": kind,
        "name": "Public example",
        "description": "Synthetic package fixture",
        "license": "Apache-2.0",
        "platform": {"min": "0.19.0", "max_exclusive": "1.0.0"},
        "entry": "entry.json",
        "dependencies": dependencies or [],
        "files": {
            p.relative_to(root).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)}
            for p in root.rglob("*")
            if p.is_file() and p.name != "package.json"
        },
    }
    (root / "package.json").write_text(json.dumps(manifest))
    return manifest


def test_sdk_does_not_import_application_simulator_or_model_stack():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import robogogogo_sdk; "
            "assert not {'robogogogo','fastapi','numpy','torch','gymnasium','jax'} & sys.modules.keys()",
        ],
        check=True,
    )


def test_sdk_checks_files_platform_versions_and_inventory(tmp_path):
    (tmp_path / "entry.json").write_text('{"steps":400}')
    seal(tmp_path)
    verify_package(tmp_path, platform_version="0.19.0")
    with pytest.raises(ValueError, match="incompatible"):
        verify_package(tmp_path, platform_version="1.0.0")
    (tmp_path / "entry.json").write_text('{"steps":40}')
    with pytest.raises(ValueError, match="checksum"):
        verify_package(tmp_path)
    seal(tmp_path)
    (tmp_path / ".env").write_text("SYNTHETIC_FIXTURE=not-a-credential")
    with pytest.raises(ValueError, match="unlisted"):
        verify_package(tmp_path)


def test_sdk_rejects_private_settings_and_machine_paths(tmp_path):
    (tmp_path / "entry.json").write_text('{"api_key":"synthetic-example"}')
    seal(tmp_path)
    with pytest.raises(ValueError, match="portable execution"):
        verify_package(tmp_path)
    (tmp_path / "entry.json").write_text('{"path":"/private/machine/file"}')
    seal(tmp_path, kind="environment")
    with pytest.raises(ValueError, match="machine-specific"):
        verify_package(tmp_path)


def test_sdk_rejects_executable_content_even_when_listed(tmp_path):
    (tmp_path / "entry.json").write_text("{}")
    (tmp_path / "execute.py").write_text('raise RuntimeError("never execute content")')
    seal(tmp_path, kind="workflow")
    with pytest.raises(ValueError, match="data-only"):
        verify_package(tmp_path)


def test_sdk_preserves_nested_asset_licenses(tmp_path):
    (tmp_path / "entry.json").write_text('{"steps":400}')
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets/LICENSE").write_text("Synthetic license fixture")
    seal(tmp_path)
    verify_package(tmp_path)


@pytest.mark.parametrize("kind", ["environment", "policy", "pipeline", "workflow", "settings"])
def test_shared_entry_schemas_reject_malformed_components(tmp_path, kind):
    schema = entry_schema(kind)
    Draft202012Validator.check_schema(schema)
    (tmp_path / "entry.json").write_text('{"wrong-field":true}')
    seal(tmp_path, kind=kind)
    with pytest.raises(ValueError, match="entry|portable execution"):
        verify_package(tmp_path)


def test_format_reference_covers_package_and_training_boundaries():
    formats = data_formats()
    assert formats["schema"] == "robogogogo-data-formats-v1"
    identities = [item["id"] for item in formats["formats"]]
    assert len(set(identities)) == len(identities)
    assert {
        "environment",
        "policy",
        "workflow",
        "pipeline",
        "settings",
        "model-release",
        "episode",
        "training-data",
        "dataset-contract",
    } <= set(identities)


def test_large_tokenizer_is_literal_data_but_configuration_paths_stay_portable(tmp_path):
    (tmp_path / "entry.json").write_text('{"steps":400}')
    tokenizer = {
        "model": {"type": "BPE", "vocab": {"/": 0}, "merges": [["/", "foo"]]},
        "added_tokens": [{"id": 0, "content": "/", "special": False}],
        "version": "1.0",
    }
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps(tokenizer) + " " * 8_000_000)
    seal(tmp_path)
    verify_package(tmp_path)
    tokenizer["model"]["weights_path"] = "/private/model"
    path.write_text(json.dumps(tokenizer))
    seal(tmp_path)
    with pytest.raises(ValueError, match="machine-specific"):
        verify_package(tmp_path)
    path.unlink()
    (tmp_path / "ordinary.json").write_text("{}" + " " * 8_000_000)
    seal(tmp_path)
    with pytest.raises(ValueError, match="exceeds 8 MB"):
        verify_package(tmp_path)
