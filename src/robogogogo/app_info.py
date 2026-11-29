"""Describe the main application without simulator or model initialization."""

from importlib import metadata


def register_app_info(app, service="workbench"):
    if service != "workbench":
        raise ValueError("Only the general workflow workbench is supported")

    @app.get("/api/app")
    def app_info():
        try:
            version = metadata.version("robogogogo")
        except metadata.PackageNotFoundError:
            version = "source checkout"
        return {
            "product": "robogogogo",
            "service": "workbench",
            "label": "Workflow workbench",
            "home": "/workbench/",
            "version": version,
            "features": ["workbench"],
        }
