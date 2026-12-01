"""Immutable local workflow drafts for reopenable workbench URLs."""

import hashlib
import json
import re
from pathlib import Path

from .graph import NODES, SCHEMA


def save_draft(workspace, graph):
    # Drafts can have disconnected nodes while being edited. Execution still
    # requires the full graph validator; saving never starts a job or setup.
    if (
        not isinstance(graph, dict)
        or graph.get("schema") != SCHEMA
        or not isinstance(graph.get("name"), str)
        or len(graph["name"]) > 120
        or not isinstance(graph.get("nodes"), list)
        or len(graph["nodes"]) > 64
        or not isinstance(graph.get("edges"), list)
        or len(graph["edges"]) > 128
        or any(
            not isinstance(n, dict)
            or n.get("type") not in NODES
            or not isinstance(n.get("id"), str)
            or not isinstance(n.get("parameters"), dict)
            or not isinstance(n.get("position"), dict)
            for n in graph["nodes"]
        )
    ):
        raise ValueError("Not a supported workbench draft")
    payload = json.dumps(graph, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if len(payload) > 1_000_000:
        raise ValueError("Workflow draft exceeds 1 MB")
    identity = hashlib.sha256(payload).hexdigest()
    directory = Path(workspace) / "drafts"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{identity}.json"
    try:
        with target.open("xb") as stream:
            stream.write(payload)
    except FileExistsError:
        pass
    return {"id": identity}


def load_draft(workspace, identity):
    if not re.fullmatch(r"[a-f0-9]{64}", identity):
        raise ValueError("Invalid workflow draft identity")
    payload = (Path(workspace) / "drafts" / f"{identity}.json").read_bytes()
    if len(payload) > 1_000_000 or hashlib.sha256(payload).hexdigest() != identity:
        raise ValueError("Workflow draft content does not match its identity")
    return {"id": identity, "graph": json.loads(payload)}
