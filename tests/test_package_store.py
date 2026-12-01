import copy
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from robogogogo.packages.builders import seal
from robogogogo.packages.compiler import compile_workflow, document
from robogogogo.packages.store import PackageStore
from robogogogo.workbench.workflows.api import create_app
from robogogogo.workbench.workflows.graph import templates


def package(root, entry, *, kind="settings", identity="example/defaults", dependencies=None):
    root.mkdir()
    (root / "entry.json").write_text(json.dumps(entry))
    seal(
        root,
        identity=identity,
        package_version="0.1.0",
        kind=kind,
        name="Independent package",
        description="Synthetic public fixture",
        dependencies=dependencies,
    )
    return root


def test_export_import_into_another_workspace_preserves_identity(tmp_path):
    store = PackageStore(tmp_path / "one")
    result = store.install(package(tmp_path / "source", {"steps": 400}))
    output = store.export(result["sha256"], tmp_path / "shared.zip")
    other = PackageStore(tmp_path / "two")
    assert other.install(output) == result
    assert document(other, result) == {"steps": 400}
    with zipfile.ZipFile(output) as archive:
        assert set(archive.namelist()) == {"package.json", "entry.json"}
        assert str(tmp_path).encode() not in archive.read("entry.json")
    (tmp_path / "source/entry.json").write_text('{"steps":40}')
    seal(
        tmp_path / "source",
        identity=result["id"],
        package_version="0.1.0",
        kind="settings",
        name="Changed",
        description="Changed",
    )
    with pytest.raises(ValueError, match="immutable"):
        store.install(tmp_path / "source")
    assert len(store.list()) == 1


def test_missing_dependency_and_bad_graph_leave_no_installed_package(tmp_path):
    source = package(tmp_path / "dependency", {"steps": 400})
    store = PackageStore(tmp_path / "workspace")
    dependency = {"id": "example/missing", "version": "0.1.0", "sha256": "a" * 64}
    dependent = package(
        tmp_path / "dependent",
        {"policy": {"kind": "zero"}},
        kind="policy",
        identity="example/dependent",
        dependencies=[dependency],
    )
    with pytest.raises(ValueError, match="installed"):
        store.install(dependent)
    assert store.list() == []
    with pytest.raises((ValueError, KeyError)):
        store.install(package(tmp_path / "invalid", {"schema": "invalid"}, kind="workflow"))
    assert store.list() == []
    assert store.install(source)["id"] == "example/defaults"


def test_zip_traversal_and_hidden_files_are_rejected(tmp_path):
    store = PackageStore(tmp_path / "workspace")
    for name in ("../outside.json", ".env", "/absolute.json"):
        path = tmp_path / "malformed.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(name, "synthetic")
        with pytest.raises(ValueError, match="relative"):
            store.install(path)
    assert not (tmp_path / "outside.json").exists()
    assert store.list() == []


def test_pipeline_composition_uses_pinned_dependencies(tmp_path):
    store = PackageStore(tmp_path / "workspace")
    base = copy.deepcopy(templates()[0]["graph"])
    pipeline_graph = {
        **base,
        "nodes": [n for n in base["nodes"] if n["type"] != "report"],
        "edges": [e for e in base["edges"] if e["target"] != "inspect"],
    }
    # The recorded sample emits the same typed run/episodes artifacts as a rollout.
    sample = next(n for n in pipeline_graph["nodes"] if n["type"] == "sample")
    entry = {
        "graph": pipeline_graph,
        "inputs": {},
        "outputs": {"run": {"node": sample["id"], "port": "run"}},
    }
    selected = store.install(
        package(tmp_path / "pipeline", entry, kind="pipeline", identity="example/recorded")
    )
    dependency = {k: selected[k] for k in ("id", "version", "sha256")}
    graph = {
        "schema": base["schema"],
        "name": "Compose independent pipeline",
        "nodes": [
            {
                "id": "nested",
                "type": "pipeline",
                "position": {"x": 0, "y": 0},
                "parameters": {"package": selected["id"], "version": selected["version"]},
            },
            {"id": "inspect", "type": "report", "position": {"x": 400, "y": 0}, "parameters": {}},
        ],
        "edges": [
            {
                "id": "inspect-run",
                "source": "nested",
                "target": "inspect",
                "source_port": "run",
                "target_port": "run",
            }
        ],
    }
    workflow = store.install(
        package(
            tmp_path / "workflow",
            graph,
            kind="workflow",
            identity="example/experiment",
            dependencies=[dependency],
        )
    )
    compiled = compile_workflow(store, workflow)
    assert all(node["type"] != "pipeline" for node in compiled["nodes"])
    assert len(compiled["package_lock"]["packages"]) == 2
    (store.path(selected["sha256"]) / "entry.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        compile_workflow(store, workflow)


def test_package_api_catalog_and_export(tmp_path):
    source = package(
        tmp_path / "source", templates()[0]["graph"], kind="workflow", identity="example/recorded"
    )
    with TestClient(create_app(workspace=tmp_path / "workspace/jobs")) as client:
        response = client.post("/api/workbench/packages/install", json={"path": str(source)})
        assert response.status_code == 200, response.text
        selected = response.json()
        graph = client.get(f"/api/workbench/packages/{selected['sha256']}/workflow").json()["graph"]
        assert graph["package_lock"]["packages"][0]["sha256"] == selected["sha256"]
        assert any(
            t["id"] == "package-" + selected["sha256"]
            for t in client.get("/api/workbench/catalog").json()["templates"]
        )
        exported = client.get(f"/api/workbench/packages/{selected['sha256']}/export")
        assert exported.status_code == 200 and exported.content.startswith(b"PK")


def test_all_bundled_content_packages_verify_and_install(tmp_path):
    from robogogogo.packages.builtins import entries

    store = PackageStore(tmp_path / "workspace")
    for folder, manifest in entries():
        assert store.install(Path(str(folder)))["id"] == manifest["id"]
    assert len(store.list()) >= 18


def test_profile_updates_both_native_and_rollout_horizons(tmp_path):
    store = PackageStore(tmp_path / "workspace")
    graph = next(t["graph"] for t in templates() if t["id"] == "policy")
    workflow = store.install(
        package(tmp_path / "workflow", graph, kind="workflow", identity="example/experiment")
    )
    profile = store.install(package(tmp_path / "profile", {"steps": 800, "seeds": [2]}))
    compiled = compile_workflow(store, workflow, settings=profile)
    assert (
        next(n for n in compiled["nodes"] if n["type"] == "task")["parameters"]["config"][
            "max_steps"
        ]
        == 800
    )
    assert next(n for n in compiled["nodes"] if n["type"] == "rollout")["parameters"] == {
        "steps": 800,
        "seeds": [2],
    }
    assert compiled["settings_lock"]["packages"][0]["sha256"] == profile["sha256"]


def test_conflicting_transitive_versions_do_not_install_root(tmp_path):
    store = PackageStore(tmp_path / "workspace")
    first = store.install(package(tmp_path / "first", {"steps": 400}))
    second_path = package(tmp_path / "second", {"steps": 800})
    seal(
        second_path,
        identity=first["id"],
        package_version="0.2.0",
        kind="settings",
        name="Second version",
        description="Synthetic fixture",
    )
    second = store.install(second_path)
    branches = []
    for index, leaf in enumerate((first, second)):
        pin = {key: leaf[key] for key in ("id", "version", "sha256")}
        branch = store.install(
            package(
                tmp_path / f"branch-{index}",
                {"policy": {"kind": "zero"}},
                kind="policy",
                identity=f"example/branch-{index}",
                dependencies=[pin],
            )
        )
        branches.append({key: branch[key] for key in ("id", "version", "sha256")})
    before = store.list()
    root = package(
        tmp_path / "root",
        templates()[0]["graph"],
        kind="workflow",
        identity="example/conflict",
        dependencies=branches,
    )
    with pytest.raises(ValueError, match="Conflicting"):
        store.install(root)
    assert store.list() == before


def test_documented_examples_compose_and_format_api_matches_sdk(tmp_path):
    from robogogogo_sdk import data_formats

    source = Path(__file__).resolve().parents[1] / "examples/packages"
    store = PackageStore(tmp_path / "workspace")
    for name in (
        "pendulum-environment",
        "zero-policy",
        "pendulum-pipeline",
        "pendulum-workflow",
        "short-settings",
    ):
        store.install(source / name)
    workflow = store.get("example/pendulum-workflow", "0.1.0")
    graph = compile_workflow(store, workflow, settings=store.get("example/short-settings", "0.1.0"))
    assert next(n for n in graph["nodes"] if n["type"] == "rollout")["parameters"] == {
        "steps": 50,
        "seeds": [0],
    }
    assert len(graph["package_lock"]["packages"]) == 4
    with TestClient(create_app(workspace=tmp_path / "api/jobs")) as client:
        response = client.get("/api/workbench/formats")
        assert response.status_code == 200
        assert response.json() == {**data_formats(), "workspace_root": str(tmp_path / "api")}
