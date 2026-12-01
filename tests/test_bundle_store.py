import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from robogogogo_sdk.bundles import export_bundle
from robogogogo_sdk.packages import sha256

from robogogogo.packages.builders import seal
from robogogogo.packages.compiler import compile_workflow
from robogogogo.packages.store import PackageStore
from robogogogo.workbench.workflows.api import create_app

EXAMPLES = Path(__file__).resolve().parents[1] / "examples/packages"
COMPONENTS = ("pendulum-environment", "zero-policy", "pendulum-pipeline", "pendulum-workflow")


def installed_example(root):
    store = PackageStore(root)
    for name in COMPONENTS:
        store.install(EXAMPLES / name)
    return store, store.get("example/pendulum-workflow", "0.1.0")


def test_one_bundle_installs_transitive_components_and_exports_again(tmp_path):
    first, selected = installed_example(tmp_path / "source")
    output = first.export(selected["sha256"], tmp_path / "workflow.zip", include_dependencies=True)
    target = PackageStore(tmp_path / "target")
    assert target.install(output) == selected
    assert len(target.list()) == 4
    graph = compile_workflow(target, selected)
    assert len(graph["package_lock"]["packages"]) == 4
    assert all(n["type"] != "pipeline" for n in graph["nodes"])
    assert target.install(output) == selected
    assert len(target.list()) == 4
    reopened = PackageStore(tmp_path / "target")
    assert compile_workflow(reopened, reopened.by_hash(selected["sha256"])) == graph
    plain = reopened.export(selected["sha256"], tmp_path / "plain.zip")
    with zipfile.ZipFile(plain) as archive:
        assert "package.json" in archive.namelist() and "bundle.json" not in archive.namelist()
    shared = reopened.export(selected["sha256"], tmp_path / "again.zip", include_dependencies=True)
    assert PackageStore(tmp_path / "third").install(shared) == selected


def test_bundle_reuses_existing_components_without_duplicate_catalog_rows(tmp_path):
    first, selected = installed_example(tmp_path / "source")
    output = first.export(selected["sha256"], tmp_path / "workflow.zip", include_dependencies=True)
    target = PackageStore(tmp_path / "target")
    target.install(EXAMPLES / "zero-policy")
    assert target.install(output) == selected
    assert len(target.list()) == 4
    target.install(EXAMPLES / "pendulum-environment")
    assert len(target.list()) == 4
    compile_workflow(target, selected)


def test_conflicting_component_rejects_entire_bundle(tmp_path):
    first, selected = installed_example(tmp_path / "source")
    output = first.export(selected["sha256"], tmp_path / "workflow.zip", include_dependencies=True)
    changed = tmp_path / "different-policy"
    changed.mkdir()
    (changed / "entry.json").write_text('{"policy":{"kind":"random"}}')
    seal(
        changed,
        identity="example/zero-policy",
        package_version="0.1.0",
        kind="policy",
        name="Conflicting fixture",
        description="Same identity with different contents",
    )
    target = PackageStore(tmp_path / "target")
    target.install(changed)
    before = target.list()
    with pytest.raises(ValueError, match="immutable"):
        target.install(output)
    assert target.list() == before
    assert list(target.bundles.iterdir()) == []


def test_invalid_graph_rolls_back_all_staged_dependencies(tmp_path):
    root = tmp_path / "invalid-workflow"
    root.mkdir()
    leaf = EXAMPLES / "zero-policy"
    leaf_manifest = json.loads((leaf / "package.json").read_text())
    dependency = {
        "id": leaf_manifest["id"],
        "version": leaf_manifest["version"],
        "sha256": sha256(leaf / "package.json"),
    }
    (root / "entry.json").write_text(
        json.dumps(
            {
                "schema": "robogogogo-workflow-v1",
                "name": "Invalid graph fixture",
                "nodes": [{"id": "bad", "type": "not-an-installed-node"}],
                "edges": [],
            }
        )
    )
    seal(
        root,
        identity="example/invalid",
        package_version="0.1.0",
        kind="workflow",
        name="Invalid fixture",
        description="Schema-valid but not executable",
        dependencies=[dependency],
    )
    output = export_bundle(
        [root, leaf], tmp_path / "invalid.zip", root=sha256(root / "package.json")
    )
    target = PackageStore(tmp_path / "target")
    with pytest.raises(ValueError, match="Unknown node"):
        target.install(output)
    assert target.list() == []
    assert list(target.bundles.iterdir()) == []
    assert target._pending == target._pending_entries == {}


def test_tampered_bundle_and_aggregate_size_budget_leave_store_unchanged(tmp_path):
    first, selected = installed_example(tmp_path / "source")
    output = first.export(selected["sha256"], tmp_path / "workflow.zip", include_dependencies=True)
    target = PackageStore(tmp_path / "target")
    with pytest.raises(ValueError, match="budget"):
        target.install(output, max_gb=0.000001)
    corrupt = tmp_path / "tampered.zip"
    with zipfile.ZipFile(output) as source, zipfile.ZipFile(corrupt, "w") as archive:
        for name in source.namelist():
            archive.writestr(name, b"changed" if name.endswith("entry.json") else source.read(name))
    with pytest.raises(ValueError, match="checksum"):
        target.install(corrupt)
    assert target.list() == []
    assert list(target.bundles.iterdir()) == []


def test_other_store_cannot_see_partially_validated_bundle(tmp_path, monkeypatch):
    import robogogogo.packages.compiler as compiler

    first, selected = installed_example(tmp_path / "source")
    output = first.export(selected["sha256"], tmp_path / "workflow.zip", include_dependencies=True)
    target = PackageStore(tmp_path / "target")
    observer = PackageStore(tmp_path / "target")
    validate, snapshots = compiler.validate_content, []

    def observe(store, package):
        snapshots.append(observer.list())
        validate(store, package)

    monkeypatch.setattr(compiler, "validate_content", observe)
    target.install(output)
    assert len(snapshots) == 4 and all(snapshot == [] for snapshot in snapshots)
    assert len(observer.list()) == 4


def test_api_export_cache_and_bundle_import_preserve_the_root_lock(tmp_path):
    first, selected = installed_example(tmp_path / "source")
    with TestClient(create_app(workspace=tmp_path / "source/jobs")) as client:
        for query in ("", "?include_dependencies=true"):
            response = client.get(f"/api/workbench/packages/{selected['sha256']}/export{query}")
            assert response.status_code == 200, response.text
            assert (
                client.get(f"/api/workbench/packages/{selected['sha256']}/export{query}").content
                == response.content
            )
        output = tmp_path / "from-api.zip"
        output.write_bytes(response.content)
    with TestClient(create_app(workspace=tmp_path / "target/jobs")) as client:
        response = client.post("/api/workbench/packages/install", json={"path": str(output)})
        assert response.status_code == 200, response.text
        assert response.json() == selected
        graph = client.get(f"/api/workbench/packages/{selected['sha256']}/workflow").json()["graph"]
        assert graph["package_lock"] == first.lock(selected)


def test_invalid_zip_is_a_user_error_and_leaves_no_partial_install(tmp_path):
    output = tmp_path / "invalid.zip"
    output.write_bytes(b"Not a ZIP fixture")
    target = PackageStore(tmp_path / "target")
    with pytest.raises(ValueError, match="Invalid package or bundle ZIP"):
        target.install(output)
    assert target.list() == []
    assert not list(target.root.glob(".import-*"))
