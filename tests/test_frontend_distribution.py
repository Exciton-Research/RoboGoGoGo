"""Clean Python/Git installs serve every tool from the tracked UI archive."""

import subprocess
import sys

from fastapi.testclient import TestClient

from robogogogo import frontend


def test_bundle_replaces_missing_build_and_repairs_partial_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(frontend, "PACKAGED_FRONTEND", tmp_path / "no-generated-web")
    directory = frontend.frontend_directory(tmp_path)
    for page in frontend.REQUIRED_PAGES:
        assert (directory / page).is_file()
    for name in ("openvla", "dual-arm", "xarm"):
        assert (directory / f"examples/{name}.jpg").read_bytes().startswith(b"\xff\xd8")
    assert frontend.frontend_directory(tmp_path) == directory
    (directory / "examples/panda/index.html").unlink()
    assert frontend.frontend_directory(tmp_path) == directory
    assert (directory / "examples/panda/index.html").is_file()


def test_explicit_developer_assets_are_respected(tmp_path):
    supplied = tmp_path / "custom"
    assert frontend.frontend_directory(tmp_path / "workspace", supplied) == supplied
    assert not supplied.exists()


def test_optional_panda_serves_bundle_without_creating_a_simulation(tmp_path, monkeypatch):
    from robogogogo.demo.__main__ import create_app

    monkeypatch.setattr(frontend, "PACKAGED_FRONTEND", tmp_path / "no-generated-web")
    with TestClient(
        create_app(tmp_path / "assets", recordings=tmp_path / "episodes"),
        base_url="http://localhost",
    ) as client:
        assert client.get("/", follow_redirects=False).headers["location"] == "/examples/panda/"
        assert client.get("/api/app").json()["service"] == "panda"
        for route in ("/examples/panda/", "/help/", "/workbench/", "/examples/openvla.jpg"):
            assert client.get(route).status_code == 200
    assert not (tmp_path / "assets").exists()


def test_prototype_serves_bundle_without_starting_native_workspace(tmp_path, monkeypatch):
    from robogogogo.studio.api import create_app

    monkeypatch.setattr(frontend, "PACKAGED_FRONTEND", tmp_path / "no-generated-web")

    def unexpected_workspace(*args, **kwargs):
        raise AssertionError("Static requests must not initialize the prototype")

    # No lifespan: exercise static routing independently of JAX initialization.
    client = TestClient(
        create_app(project_dir=tmp_path, _workspace_factory=unexpected_workspace),
        base_url="http://localhost",
    )
    try:
        assert client.get("/", follow_redirects=False).headers["location"] == "/simulation/"
        assert client.get("/api/app").json()["service"] == "prototype"
        for route in ("/simulation/", "/workflow/", "/hardware/", "/execution/", "/help/"):
            assert client.get(route).status_code == 200
    finally:
        client.close()


def test_frontend_discovery_does_not_import_native_packages():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import robogogogo.frontend; "
            "assert not {'jax','torch','mujoco','robosuite','mani_skill'} & sys.modules.keys()",
        ],
        check=True,
    )
