"""Service discovery must keep unavailable tools from issuing native API calls."""

import subprocess
import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from robogogogo.app_info import SERVICES, register_app_info
from robogogogo.workbench.workflows.api import create_app


@pytest.mark.parametrize("service", list(SERVICES))
def test_app_info_identifies_service_and_routes_without_loading_simulators(service, monkeypatch):
    monkeypatch.setattr("robogogogo.app_info.util.find_spec", lambda name: object())
    app = FastAPI()
    register_app_info(app, service)
    with TestClient(app) as client:
        response = client.get("/api/app")
        assert response.status_code == 200
        value = response.json()
        assert value["service"] == service
        assert value["features"] == SERVICES[service]["features"]
        assert value["home"] == SERVICES[service]["home"]


def test_missing_optional_panda_packages_do_not_advertise_a_working_demo(monkeypatch):
    monkeypatch.setattr("robogogogo.app_info.util.find_spec", lambda name: None)
    app = FastAPI()
    register_app_info(app, "prototype")
    with TestClient(app) as client:
        assert client.get("/api/app").json()["features"] == ["prototype"]
    assert SERVICES["prototype"]["features"] == ["prototype", "panda"]


def test_partial_panda_install_without_gymnasium_stays_on_setup_page(monkeypatch):
    monkeypatch.setattr(
        "robogogogo.app_info.util.find_spec", lambda name: None if name == "gymnasium" else object()
    )
    app = FastAPI()
    register_app_info(app, "panda")
    with TestClient(app) as client:
        assert client.get("/api/app").json()["features"] == []


def test_workbench_routes_and_optional_static_pages_remain_accessible(tmp_path):
    static = tmp_path / "frontend"
    for route in [
        "workbench",
        "examples",
        "examples/panda",
        "help",
        "simulation",
        "hardware",
        "workflow",
        "execution",
    ]:
        folder = static / route
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "index.html").write_text(route)
    with TestClient(create_app(workspace=tmp_path / "jobs", static=static)) as client:
        assert client.get("/", follow_redirects=False).headers["location"] == "/workbench/"
        assert client.get("/api/app").json()["features"] == ["workbench"]
        assert client.get("/examples/panda/").text == "examples/panda"
        assert client.get("/api/demo/scene").status_code == 404
        assert client.get("/api/hardware").status_code == 404


def test_app_info_import_has_no_native_initialization():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from robogogogo.app_info import SERVICES; assert not {'jax','torch','mujoco','robosuite','mani_skill'} & sys.modules.keys()",
        ],
        check=True,
    )
