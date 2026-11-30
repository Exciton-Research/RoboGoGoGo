"""Immutable, hash-pinned episode selections for export and checkpoint retesting."""

import copy
import hashlib
import json
import re
import time
import uuid
from pathlib import Path

from ..episodes import Episode
from ..lerobot_export import dataset_contract
from ..policies import recorded_instruction
from .graph import SCHEMA, templates, validate_graph


def archive_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Selections:
    def __init__(self, jobs):
        self.jobs = jobs
        self.root = jobs.root.parent / "selections"
        self.root.mkdir(parents=True, exist_ok=True)

    def list(self):
        return sorted(
            (json.loads(p.read_text()) for p in self.root.glob("*.json")),
            key=lambda v: v["created_at"],
            reverse=True,
        )

    def get(self, identity):
        if not re.fullmatch(r"[a-f0-9]{32}", identity):
            raise KeyError(identity)
        try:
            return json.loads((self.root / f"{identity}.json").read_text())
        except FileNotFoundError:
            raise KeyError(identity) from None

    def archive(self, job, path):
        value = self.jobs.get(job)
        allowed = {
            a["path"]
            for n in value["nodes"].values()
            for a in n["artifacts"]
            if a["kind"] == "episode"
        }
        root = self.jobs.root / job
        target = (root / path).resolve()
        if path not in allowed or not target.is_relative_to(root) or not target.is_file():
            raise ValueError("Select a registered episode recording from a run")
        return target

    def create(self, value):
        name, items = value.get("name"), value.get("episodes")
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 120:
            raise ValueError("Give the dataset selection a name of 1–120 characters")
        if not isinstance(items, list) or not 1 <= len(items) <= 256:
            raise ValueError("Select 1–256 distinct episodes")
        rows, seen, contract, environment = [], set(), None, None
        for item in items:
            if not isinstance(item, dict) or not all(
                isinstance(item.get(k), str) for k in ("job", "path")
            ):
                raise ValueError(
                    "Each selected episode needs a run ID and registered recording path"
                )
            key = (item["job"], item["path"])
            if key in seen:
                raise ValueError("Select each episode only once")
            seen.add(key)
            archive = self.archive(*key)
            episode = Episode(archive)
            current = dataset_contract(episode.spec)
            if contract is not None and current != contract:
                raise ValueError(
                    "Selected episodes have different robot, cameras, state, actions or control rates; export separate datasets"
                )
            contract, environment = current, environment or episode.spec.config.to_dict()
            note = item.get("note", "")
            if not isinstance(note, str) or len(note) > 1000:
                raise ValueError("Episode notes must be strings up to 1000 characters")
            rows.append(
                dict(
                    job=key[0],
                    path=key[1],
                    sha256=archive_hash(archive),
                    note=note,
                    instruction=recorded_instruction(episode),
                    seed=episode.manifest["seed"],
                    steps=episode.steps,
                    success=episode.summary()["success"],
                    policy=episode.manifest.get("policy"),
                )
            )
        result = dict(
            id=uuid.uuid4().hex,
            schema="robogogogo-selection-v1",
            name=name.strip(),
            created_at=time.time(),
            episodes=rows,
            environment=environment,
            contract=dict(
                dataset_contract=contract,
                camera_keys={
                    camera: f"camera_{i}" for i, camera in enumerate(contract["camera_shapes"])
                },
            ),
        )
        temporary = self.root / f"{result['id']}.tmp"
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False))
        temporary.replace(self.root / f"{result['id']}.json")
        return result

    def paths(self, identity):
        result = []
        for row in self.get(identity)["episodes"]:
            path = self.archive(row["job"], row["path"])
            if archive_hash(path) != row["sha256"]:
                raise ValueError(
                    "Selected source recording changed since curation; create a new selection"
                )
            result.append(path)
        return result

    def export_graph(self, identity, *, videos=False):
        value = self.get(identity)
        self.paths(identity)
        graph = dict(
            schema=SCHEMA,
            name=f"Export {value['name']}"[:120],
            nodes=[
                dict(
                    id="selection",
                    type="selection",
                    position=dict(x=0, y=0),
                    parameters=dict(selection=identity),
                ),
                dict(
                    id="export",
                    type="dataset",
                    position=dict(x=350, y=0),
                    parameters=dict(videos=videos),
                ),
                dict(
                    id="goal",
                    type="goal",
                    position=dict(x=0, y=240),
                    parameters=dict(
                        text=value["episodes"][0]["instruction"]
                        or value["environment"]["instruction"]
                    ),
                ),
            ],
            edges=[
                dict(
                    id="selection-export",
                    source="selection",
                    target="export",
                    source_port="episodes",
                    target_port="episodes",
                )
            ],
        )
        return validate_graph(graph)[0]

    def retest(self, identity, imported):
        from .evaluations import plan_evaluation

        selection = self.get(identity)
        self.paths(identity)
        original = self.jobs.get(selection["episodes"][0]["job"])["graph"]
        if any(n["type"] == "sample" for n in original["nodes"]):
            original = copy.deepcopy(next(t["graph"] for t in templates() if t["id"] == "policy"))
            next(n for n in original["nodes"] if n["type"] == "policy")["parameters"] = dict(
                kind="zero"
            )
            baseline_id = "zero-control"
        else:
            original = copy.deepcopy(original)
            baseline_id = "original-policy"
        spec = dict(
            schema="robogogogo-evaluation-v1",
            name="Retest updated checkpoint",
            seeds=[0, 1],
            steps=400,
            environments=[
                dict(
                    id="selected-environment",
                    parameters={"config": selection["environment"]},
                    goal=selection["episodes"][0]["instruction"],
                )
            ],
            policies=[
                dict(id=baseline_id, graph=original),
                dict(id="updated-checkpoint", graph=imported["graph"]),
            ],
        )
        return plan_evaluation(spec)["specification"]
