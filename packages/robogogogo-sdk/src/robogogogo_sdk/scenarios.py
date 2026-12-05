"""Portable robotics definitions; no simulator, application, array or model imports.

Definitions and references are domain models inside existing environment content,
not additional package kinds. Runtime factories are supplied by installed providers.
"""

import copy
import hashlib
import json
from functools import lru_cache
from importlib.resources import files

from jsonschema import Draft202012Validator

KINDS = (
    "environment",
    "robot",
    "sensor_rig",
    "asset",
    "task",
    "skill",
    "program",
    "binding",
    "scenario",
)


@lru_cache(maxsize=3)
def scenario_schema(kind):
    if kind not in ("component", "composition", "generation"):
        raise ValueError("Choose component, composition or generation")
    return json.loads(
        files("robogogogo_sdk").joinpath("schemas", f"scenario-{kind}-v1.json").read_text()
    )


def scenario_hash(value):
    try:
        payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (ValueError, TypeError) as error:
        raise ValueError("Scenario models must contain finite JSON values") from error
    if len(payload.encode()) > 2_000_000:
        raise ValueError("Scenario model exceeds 2 MB")
    return hashlib.sha256(payload.encode()).hexdigest()


@lru_cache(maxsize=3)
def _validator(kind):
    return Draft202012Validator(scenario_schema(kind))


def _validate(kind, value):
    scenario_hash(value)
    error = next(_validator(kind).iter_errors(value), None)
    if error:
        path = ".".join(map(str, error.absolute_path)) or kind
        raise ValueError(f"Invalid scenario {path}: {error.message}")
    return copy.deepcopy(value)


def validate_component(value):
    value = _validate("component", value)
    if any(part in (".", "..", "") for part in value["id"].split("/")):
        raise ValueError("Component ID must be a stable name, not a filesystem path")
    if value["kind"] == "skill":
        schema = value["data"]["parameters_schema"]
        Draft202012Validator.check_schema(schema)

        def check_refs(node):
            if isinstance(node, dict):
                if "$ref" in node and not node["$ref"].startswith("#/"):
                    raise ValueError("Skill schemas must use local references")
                for child in node.values():
                    check_refs(child)
            elif isinstance(node, list):
                for child in node:
                    check_refs(child)

        check_refs(schema)
    if value["kind"] == "sensor_rig":
        names = [row["id"] for row in value["data"]["sensors"]]
        if len(set(names)) != len(names):
            raise ValueError("Sensor names must be unique")
    return value


def component_reference(value):
    value = validate_component(value)
    return {key: value[key] for key in ("kind", "id", "version")} | {"sha256": scenario_hash(value)}


def validate_composition(value):
    value = _validate("composition", value)
    for definition in value.get("definitions", []):
        validate_component(definition)
        if definition["kind"] not in ("task", "program"):
            raise ValueError("Inline authoring supports task/program data; install other providers")
    names = [row["id"] for row in value["instances"]]
    if len(set(names)) != len(names):
        raise ValueError("Scene instance names must be unique")
    for row in value["instances"]:
        quaternion = row["pose"]["rotation_xyzw"]
        if abs(sum(v * v for v in quaternion) - 1) > 1e-5:
            raise ValueError("Scene rotations must be unit XYZW quaternions")
    for row in value["robots"].values():
        if row["pose"] and abs(sum(v * v for v in row["pose"]["rotation_xyzw"]) - 1) > 1e-5:
            raise ValueError("Robot rotations must be unit XYZW quaternions")
    return value


def validate_generation_job(value):
    value = _validate("generation", value)
    validate_composition(value["composition"])
    seeds = value["train_seeds"] + value["validation_seeds"]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Train/validation seeds must be distinct and disjoint")
    return value


def validate_resolution_lock(value):
    """Check portable lock integrity without loading a provider or simulator."""
    if not isinstance(value, dict) or value.get("schema") != "roboscenario-resolution-v1":
        raise ValueError("Expected roboscenario-resolution-v1")
    composition = validate_composition(value["composition"])
    if value.get("composition_sha256") != scenario_hash(composition):
        raise ValueError("Composition differs from its resolution identity")
    if value.get("schemas_sha256") != scenario_hash(
        {kind: scenario_schema(kind) for kind in ("component", "composition", "generation")}
    ):
        raise ValueError("Scenario schema definitions differ from the resolution lock")
    refs = value.get("components", [])
    seen = {}
    for reference in refs:
        shape = copy.deepcopy(scenario_schema("composition")["properties"]["binding"])
        shape["properties"]["kind"] = {"enum": list(KINDS)}
        if next(Draft202012Validator(shape).iter_errors(reference), None):
            raise ValueError("Malformed component reference in resolution lock")
        key = (reference["kind"], reference["id"], reference["version"])
        if key in seen:
            raise ValueError("Duplicate component in resolution lock")
        seen[key] = reference

    def visit(node):
        if isinstance(node, dict):
            if set(node) == {"kind", "id", "version", "sha256"}:
                if seen.get((node["kind"], node["id"], node["version"])) != node:
                    raise ValueError("Composition reference missing from resolution lock")
            else:
                for child in node.values():
                    visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)

    visit(composition)
    for definition in composition.get("definitions", []):
        if component_reference(definition) not in refs:
            raise ValueError("Authored definition differs from resolution lock")
    providers = value.get("providers", [])
    if not providers or len({p["id"] for p in providers}) != len(providers):
        raise ValueError("Resolution needs unique provider identities")
    for provider in providers:
        if provider.get("implementation_sha256") != scenario_hash(provider["source_sha256"]):
            raise ValueError("Provider source inventory differs from implementation identity")
    return copy.deepcopy(value)
