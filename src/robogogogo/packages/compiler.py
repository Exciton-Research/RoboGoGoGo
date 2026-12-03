"""Resolve portable package references and compile graphs only on the executing host."""

import copy

from robogogogo_sdk.packages import read_json, relative_file


def document(store, package):
    store.lock(package)
    return read_json(store.path(package["sha256"]) / package["entry"])


def materialize(store, package, value):
    lock = store.lock(package)
    allowed = {p["id"]: p for p in lock["packages"]}

    def resolve(value):
        if isinstance(value, dict):
            return {key: resolve(child) for key, child in value.items()}
        if isinstance(value, list):
            return [resolve(child) for child in value]
        if isinstance(value, str) and value.startswith("package://"):
            parts = value[len("package://") :].split("/")
            if parts[0] == "self":
                owner, name = package, "/".join(parts[1:])
            else:
                identity, name = "/".join(parts[:2]), "/".join(parts[2:])
                if identity not in allowed:
                    raise ValueError("Reference is not in the package dependency lock")
                owner = store.by_hash(allowed[identity]["sha256"])
            path = relative_file(store.path(owner["sha256"]), name)
            if not (
                name in owner["files"] or any(p.startswith(name + "/") for p in owner["files"])
            ):
                raise ValueError("Package reference is outside the declared inventory")
            return str(path)
        return value

    return resolve(value)


def validate_content(store, package):
    from ..workbench.workflows.graph import NODES, task_config

    entry = document(store, package)
    if not isinstance(entry, dict):
        raise ValueError("Package entry must be a JSON object")
    if package["kind"] == "workflow":
        compile_workflow(store, package)
    elif package["kind"] == "environment":
        if not isinstance(entry.get("presets"), list) or not entry["presets"]:
            raise ValueError("Environment package needs a nonempty presets list")
        for preset in materialize(store, package, entry)["presets"]:
            if not isinstance(preset.get("name"), str) or not isinstance(
                preset.get("description"), str
            ):
                raise ValueError("Environment presets require a name and description")
            task_config({"config": preset["config"]})
    elif package["kind"] == "policy":
        if not isinstance(entry.get("recipe"), dict) and (
            not isinstance(entry.get("policy"), dict) or not entry["policy"].get("kind")
        ):
            raise ValueError("Policy package needs a policy descriptor")
    elif package["kind"] == "pipeline":
        nodes = {node["id"]: node for node in entry["graph"]["nodes"]}
        if not nodes or len(nodes) > 64:
            raise ValueError("Pipeline requires 1–64 nodes")
        for direction, ports in (("inputs", "inputs"), ("outputs", "outputs")):
            for name, port in entry[direction].items():
                node = nodes.get(port["node"])
                if (
                    node is None
                    or node["type"] not in NODES
                    or name != port["port"]
                    or name not in NODES[node["type"]][ports]
                ):
                    raise ValueError("Pipeline exports must map matching typed node ports")


def compile_workflow(store, package, *, settings=None):
    from ..workbench.workflows.graph import task_config, validate_graph

    if package["kind"] != "workflow":
        raise ValueError("Select a complete workflow package")
    graph = copy.deepcopy(document(store, package))
    graph = expand_graph(store, package, graph)
    graph = materialize(store, package, graph)
    if settings:
        if settings["kind"] != "settings":
            raise ValueError("Choose a settings package")
        defaults = document(store, settings)
        for node in graph["nodes"]:
            if node["type"] == "task" and ({"steps", "camera_size"} & defaults.keys()):
                node["parameters"]["config"] = task_config(node["parameters"]).to_dict()
            if node["type"] == "rollout":
                node["parameters"].update(
                    {k: defaults[k] for k in ("steps", "seeds") if k in defaults}
                )
            if node["type"] == "task" and "steps" in defaults and "config" in node["parameters"]:
                config = node["parameters"]["config"]
                config["max_steps"] = defaults["steps"]
                if "max_steps" in config.get("kwargs", {}):
                    config["kwargs"]["max_steps"] = defaults["steps"]
            if (
                node["type"] == "task"
                and "camera_size" in defaults
                and "config" in node["parameters"]
            ):
                node["parameters"]["config"]["camera_size"] = defaults["camera_size"]
            if node["type"] in {"policy", "model"} and defaults.get("device", "auto") != "auto":
                if node["type"] == "policy" and node["parameters"].get("kind") == "release":
                    if defaults["device"] != "cpu":
                        raise ValueError(
                            "This native release runtime uses CPU; choose a compatible profile"
                        )
                elif node["type"] == "model" or node["parameters"].get("kind") == "lerobot":
                    node["parameters"]["device"] = defaults["device"]
    graph["package_lock"] = store.lock(package)
    if settings:
        graph["settings_lock"] = store.lock(settings)
    return validate_graph(graph)[0]


def expand_graph(store, package, graph):
    """Compose declared package nodes before ordinary typed-DAG validation."""
    allowed = {p["id"]: p for p in store.lock(package)["packages"]}

    def dependency(parameters, kind):
        reference = allowed.get(parameters.get("package"))
        if (
            reference is None
            or reference["id"] == package["id"]
            or reference["version"] != parameters.get("version")
        ):
            raise ValueError("Graph package node must match its declared dependency lock")
        selected = store.by_hash(reference["sha256"])
        if selected["kind"] != kind:
            raise ValueError("Graph package node kind differs from its dependency")
        return selected

    for node in list(graph["nodes"]):
        parameters = node.setdefault("parameters", {})
        if node["type"] in {"task", "policy"} and parameters.get("kind") == "package":
            kind = "environment" if node["type"] == "task" else "policy"
            selected = dependency(parameters, kind)
            entry = materialize(store, selected, document(store, selected))
            if kind == "policy":
                if "policy" not in entry:
                    raise ValueError(
                        "This recipe package describes a model; use its compatible model workflow"
                    )
                node["parameters"] = entry["policy"]
            else:
                preset = entry["presets"][parameters.get("preset_index", 0)]
                node["parameters"] = {
                    key: preset[key] for key in ("config", "model_release") if key in preset
                }
        elif node["type"] == "pipeline":
            selected = dependency(parameters, "pipeline")
            entry = document(store, selected)
            inner = materialize(
                store, selected, expand_graph(store, selected, copy.deepcopy(entry["graph"]))
            )
            prefix = node["id"] + "__"
            for edge in graph["edges"]:
                if edge["target"] == node["id"]:
                    port = entry["inputs"].get(edge["target_port"])
                    if not port:
                        raise ValueError("Pipeline has no declared input port")
                    edge.update(target=prefix + port["node"], target_port=port["port"])
                if edge["source"] == node["id"]:
                    port = entry["outputs"].get(edge["source_port"])
                    if not port:
                        raise ValueError("Pipeline has no declared output port")
                    edge.update(source=prefix + port["node"], source_port=port["port"])
            graph["nodes"].remove(node)
            for child in inner["nodes"]:
                child["id"] = prefix + child["id"]
                graph["nodes"].append(child)
            for edge in inner["edges"]:
                graph["edges"].append(
                    {
                        **edge,
                        "id": prefix + edge["id"],
                        "source": prefix + edge["source"],
                        "target": prefix + edge["target"],
                    }
                )
        if len(graph["nodes"]) > 64 or len(graph["edges"]) > 128:
            raise ValueError("Expanded pipeline exceeds the workflow node/edge budget")
    return graph


def catalog(store):
    from ..workbench.workflows.graph import task_config
    from .builtins import RETIRED_PACKAGE_IDS, entries

    environments, workflows = [], []
    bundled = {manifest["id"] for _, manifest in entries()} | RETIRED_PACKAGE_IDS
    for package in store.list():
        if package["id"] in bundled:
            # Built-in IDs have one current catalog definition. Older immutable
            # versions remain installed for explicit inspection and saved workflows.
            continue
        if package["kind"] == "environment":
            entry = materialize(store, package, document(store, package))
            for index, preset in enumerate(entry["presets"]):
                task_config({"config": preset["config"]})
                environments.append(
                    {
                        **preset,
                        "id": f"package-{package['sha256']}-{index}",
                        "category": preset.get("category", "Installed packages"),
                        "assets": preset.get("assets", []),
                        "requirements": preset.get(
                            "requirements", "See package runtime requirements"
                        ),
                        "package": {k: package[k] for k in ("id", "version", "sha256")},
                    }
                )
        elif package["kind"] == "workflow":
            workflows.append(
                {
                    "id": "package-" + package["sha256"],
                    "description": package["description"],
                    "graph": compile_workflow(store, package),
                    "category": "Installed packages",
                    "requirements": "See package runtime requirements",
                    "behavior": package["name"],
                }
            )
    return environments, workflows
