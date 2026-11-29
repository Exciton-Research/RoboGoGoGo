"""Lightweight UI service discovery, without simulator or model initialization."""

from importlib import metadata, util

SERVICES = {
    "workbench": {"label": "Workflow workbench", "home": "/workbench/", "features": ["workbench"]},
    "panda": {
        "label": "Standalone Panda example",
        "home": "/examples/panda/",
        "features": ["panda"],
    },
    "prototype": {
        "label": "Prototype Studio",
        "home": "/simulation/",
        "features": ["prototype", "panda"],
    },
}


def register_app_info(app, service):
    configuration = SERVICES[service]

    @app.get("/api/app")
    def app_info():
        try:
            version = metadata.version("robogogogo")
        except metadata.PackageNotFoundError:
            version = "source checkout"
        features = list(configuration["features"])
        if "panda" in features and not all(
            util.find_spec(name) for name in ("mujoco", "trimesh", "gymnasium")
        ):
            features.remove("panda")
        return {
            "product": "RoboGoGoGo",
            "service": service,
            "version": version,
            **configuration,
            "features": features,
        }
