"""Default content ships in the same package format as external content."""

import json
from importlib.resources import files

# Retired built-in content must not reappear from older installed packages.
RETIRED_PACKAGE_IDS = frozenset({"robogogogo/maze-navigation-environments"})


def entries():
    root = files("robogogogo").joinpath("builtin_packages")
    for name in json.loads(root.joinpath("index.json").read_text()):
        folder = root.joinpath(name)
        manifest = folder.joinpath("package.json")
        if manifest.is_file():
            value = json.loads(manifest.read_text())
            yield folder, value


def presets():
    return [
        preset
        for folder, manifest in entries()
        if manifest["kind"] == "environment"
        for preset in json.loads(folder.joinpath(manifest["entry"]).read_text())["presets"]
    ]


def templates():
    values = []
    for folder, manifest in entries():
        if manifest["kind"] == "workflow":
            graph = json.loads(folder.joinpath(manifest["entry"]).read_text())
            catalog = graph.pop("catalog")
            values.append({**catalog, "graph": graph})
    return values


def model_recipes():
    return [
        json.loads(folder.joinpath(manifest["entry"]).read_text())["recipe"]
        for folder, manifest in entries()
        if manifest["kind"] == "policy"
    ]
