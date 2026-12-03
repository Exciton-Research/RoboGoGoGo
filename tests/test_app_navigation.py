"""The main app identifies itself and has no standalone app endpoints."""

import subprocess
import sys

from fastapi import FastAPI
from fastapi.testclient import TestClient

from robogogogo.app_info import register_app_info
from robogogogo.frontend import static_directory
from robogogogo.workbench.workflows.api import create_app


def test_app_info_identifies_workbench_without_loading_simulators():
    app = FastAPI()
    register_app_info(app)
    with TestClient(app) as client:
        value = client.get("/api/app").json()
        assert value["service"] == "workbench"
        assert value["features"] == ["workbench"]
        assert value["home"] == "/"
        assert value["product"] == "robogogogo"


def test_main_pages_and_removed_standalone_routes(tmp_path):
    with TestClient(
        create_app(workspace=tmp_path / "jobs", static=static_directory(tmp_path))
    ) as client:
        assert client.get("/", follow_redirects=False).status_code == 200
        legacy = client.get("/?template=sb3-panda-push&seed=0", follow_redirects=False)
        assert legacy.headers["location"] == "/workbench/?template=sb3-panda-push&seed=0"
        for route in (
            "/workbench/",
            "/simulate/",
            "/train/",
            "/runs/",
            "/library/",
            "/simulators/",
            "/examples/",
            "/help/",
        ):
            assert client.get(route).status_code == 200
        for route in (
            "/examples/panda/",
            "/simulation/",
            "/workflow/",
            "/hardware/",
            "/execution/",
            "/api/demo/scene",
            "/api/snapshot",
        ):
            assert client.get(route).status_code == 404, route


def test_app_info_import_has_no_native_initialization():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import robogogogo.app_info; assert not "
            "{'jax','torch','mujoco','robosuite','mani_skill'} & sys.modules.keys()",
        ],
        check=True,
    )
