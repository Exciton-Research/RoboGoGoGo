"""Persistent task × policy × seed evaluations using ordinary workflow jobs."""

import copy
import hashlib
import json
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from ..evaluation import trial_scope
from .graph import task_config, templates, validate_graph
from .jobs import ACTIVE, QueueFull
from .models import model_config, recipe

SCHEMA = "robogogogo-evaluation-v1"
EVALUATION_ACTIVE = {"queued", "running", "cancelling"}


def plan_evaluation(value):
    """Validate every pairing without importing simulators or downloading weights."""
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError(f"Use schema {SCHEMA}")
    name, seeds, steps = value.get("name"), value.get("seeds"), value.get("steps", 400)
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 120:
        raise ValueError("Give the evaluation a name of 1–120 characters")
    name = name.strip()
    if (
        not isinstance(seeds, list)
        or not 1 <= len(seeds) <= 32
        or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Use 1–32 distinct nonnegative seeds below 2^32")
    if type(steps) is not int or not 1 <= steps <= 10000:
        raise ValueError("Steps must be between 1 and 10000")
    environments, policies = value.get("environments"), value.get("policies")
    for group in (environments, policies):
        if not isinstance(group, list) or not 1 <= len(group) <= 16:
            raise ValueError("Choose 1–16 environments and 1–16 policy workflows")
        ids = [item.get("id") if isinstance(item, dict) else None for item in group]
        if any(
            not isinstance(i, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", i) for i in ids
        ) or len(set(ids)) != len(ids):
            raise ValueError("Environment and policy IDs must be unique simple names")
    if len(environments) * len(policies) * len(seeds) > 512:
        raise ValueError("Limit an evaluation to 512 trials")
    catalog = {item["id"]: item["graph"] for item in templates()}
    frozen = dict(
        schema=SCHEMA, name=name.strip(), seeds=seeds, steps=steps, environments=[], policies=[]
    )
    for environment in environments:
        config = replace(task_config(environment.get("parameters", {})), max_steps=steps)
        frozen["environments"].append(
            dict(
                id=environment["id"],
                parameters={"config": config.to_dict()},
                goal=environment.get("goal", config.instruction),
            )
        )
    for policy in policies:
        graph = policy.get("graph", catalog.get(policy.get("template")))
        if graph is None:
            raise ValueError(f"{policy['id']}: provide an exported graph or known template")
        graph, _ = validate_graph(graph)
        if any(n["type"] == "sample" for n in graph["nodes"]):
            raise ValueError("Recorded samples are not fresh evaluation trials")
        for kind in ("task", "rollout", "goal"):
            if sum(n["type"] == kind for n in graph["nodes"]) != 1:
                raise ValueError(
                    "Each policy workflow needs one environment, simulation and Goal node"
                )
        frozen["policies"].append(dict(id=policy["id"], graph=graph))
    cells = []
    for policy in frozen["policies"]:
        for environment in frozen["environments"]:
            graph = copy.deepcopy(policy["graph"])
            config = task_config(environment["parameters"])
            models = [n for n in graph["nodes"] if n["type"] == "model"]
            if len(models) > 1:
                raise ValueError("A policy workflow may contain at most one model node")
            if models:
                transfer = any(
                    n["parameters"].get("experimental_transfer")
                    for n in graph["nodes"]
                    if n["type"] == "adapter"
                )
                config = model_config(
                    config, recipe(models[0]["parameters"]), experimental_transfer=transfer
                )
            for node in graph["nodes"]:
                if node["type"] == "task":
                    reference = node["parameters"].get("model_release")
                    node["parameters"] = {
                        "config": config.to_dict(),
                        **({"model_release": reference} if reference else {}),
                    }
                elif node["type"] == "goal":
                    node["parameters"]["text"] = environment["goal"]
                elif node["type"] == "rollout":
                    node["parameters"].update(steps=steps, seeds=seeds)
            graph["name"] = f"{name[:60]} · {policy['id']} · {environment['id']}"[:120]
            try:
                graph, _ = validate_graph(graph)
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError(f"{policy['id']} / {environment['id']}: {error}") from error
            cells.append(dict(policy=policy["id"], environment=environment["id"], graph=graph))
    digest = hashlib.sha256(
        json.dumps(frozen, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    return dict(
        specification=frozen, sha256=digest, cells=cells, expected_trials=len(cells) * len(seeds)
    )


def diagnose_failure(error, log=""):
    text = (str(error) + "\n" + log).lower()
    for category, needles, hint in [
        (
            "gpu_memory",
            ("cuda out of memory", "cuda error: out of memory"),
            "GPU memory was exhausted. Close another model or use a smaller model/device.",
        ),
        (
            "storage",
            ("disk quota exceeded", "no space left on device"),
            "Free workspace storage or select a larger workspace.",
        ),
        (
            "rendering",
            (
                "egl_not_initialized",
                "egl_bad",
                "cannot initialize a egl",
                "glfwerror",
                "opengl platform library",
            ),
            "The native graphics renderer could not initialize. Check EGL/OpenGL support.",
        ),
        (
            "policy_timeout",
            ("timed out", "timeout", "unresponsive"),
            "The policy did not respond within its timeout. Inspect model loading and request logs.",
        ),
        (
            "action_contract",
            (
                "action shape",
                "action bounds",
                "action contract",
                "non-finite",
                "nonfinite",
                "requires libero",
                "controller",
                "state_mode",
                "camera must",
            ),
            "Check the policy's camera, state, action units, controller frame and robot contract.",
        ),
        (
            "dependency",
            ("modulenotfounderror", "importerror", "no module named"),
            "A required package is missing or incompatible in the selected isolated runtime.",
        ),
        (
            "checkpoint",
            (
                "checkpoint",
                "safetensors",
                "huggingface",
                "hugging face",
                "401 client",
                "403 client",
            ),
            "Check checkpoint files, revision, network access and model permissions.",
        ),
    ]:
        if any(needle in text for needle in needles):
            return dict(category=category, hint=hint)
    return dict(
        category="execution",
        hint="Inspect this case's workflow and logs. No task outcome is inferred from this execution error.",
    )


def outcome_counts(trials, expected):
    known = [t for t in trials if t.get("error") is None and type(t.get("success")) is bool]
    successes = sum(t["success"] for t in known)
    return dict(
        expected_trials=expected,
        recorded_trials=len(trials),
        known_outcomes=len(known),
        native_successes=successes,
        errors=sum(t.get("error") is not None for t in trials),
        unknown_or_pending=expected - len(known),
        native_success_rate=successes / expected if len(known) == expected else None,
    )


class EvaluationManager:
    def __init__(self, jobs):
        self.jobs, self.root = jobs, jobs.root.parent / "evaluations"
        self.root.mkdir(exist_ok=True)
        self.lock, self.stop = threading.RLock(), threading.Event()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="evaluation")
        self.values = {}
        for path in self.root.glob("*/evaluation.json"):
            try:
                value = json.loads(path.read_text())
                if value["id"] != path.parent.name or not re.fullmatch(
                    r"[0-9a-f]{32}", value["id"]
                ):
                    continue
                if value["status"] == "cancelling":
                    value["status"] = "cancelled"
                elif value["status"] in ACTIVE:
                    value["status"] = "interrupted"
                self.values[value["id"]] = value
                self._save(value)
            except (ValueError, KeyError, OSError):
                continue

    def _save(self, value):
        folder = self.root / value["id"]
        folder.mkdir(exist_ok=True)
        pending = folder / "evaluation.json.tmp"
        pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        pending.replace(folder / "evaluation.json")

    def get(self, identity):
        with self.lock:
            result = copy.deepcopy(self.values[identity])
        seeds = result["plan"]["specification"]["seeds"]
        for cell in result["cells"]:
            if cell["status"] in ACTIVE and cell.get("job") and cell.get("submitted", True):
                try:
                    job = self.jobs.get(cell["job"])
                except KeyError:
                    continue
                node = next((n for n in job["nodes"].values() if n["status"] == "running"), {})
                cell["progress"] = {
                    "message": node.get("message", "Waiting in the workflow queue"),
                    **(node.get("progress") or {}),
                }
        rows = []
        for policy in result["plan"]["specification"]["policies"]:
            cells = [c for c in result["cells"] if c["policy"] == policy["id"]]
            trials = [t for c in cells for t in c.get("trials", [])]
            rows.append(
                dict(
                    policy=policy["id"],
                    workflow_errors=sum(c["status"] == "failed" for c in cells),
                    **outcome_counts(trials, len(cells) * len(seeds)),
                )
            )
        result["results"] = rows
        result["completed_cases"] = sum(
            c["status"] in ("succeeded", "failed") for c in result["cells"]
        )
        result["expected_trials"] = result["plan"]["expected_trials"]
        result["name"] = result["plan"]["specification"]["name"]
        result["specification"] = result.pop("plan")["specification"]
        return result

    def list(self):
        with self.lock:
            return [
                self.get(v["id"])
                for v in sorted(self.values.values(), key=lambda v: v["created_at"], reverse=True)[
                    :100
                ]
            ]

    def submit(self, specification):
        plan = plan_evaluation(specification)
        with self.lock:
            if self.stop.is_set() or any(
                v["status"] in EVALUATION_ACTIVE for v in self.values.values()
            ):
                raise ValueError("One evaluation is already active, or the workbench is closing")
            identity = uuid.uuid4().hex
            value = dict(
                id=identity,
                sha256=plan["sha256"],
                plan=plan,
                status="queued",
                created_at=time.time(),
                cells=[
                    dict(
                        policy=c["policy"],
                        environment=c["environment"],
                        status="pending",
                        attempts=[],
                        trials=[],
                    )
                    for c in plan["cells"]
                ],
            )
            self.values[identity] = value
            self._save(value)
            self.executor.submit(self._run, identity)
            return self.get(identity)

    def cancel(self, identity):
        with self.lock:
            value = self.values[identity]
            if value["status"] in ACTIVE:
                value["status"] = "cancelled" if value["status"] == "queued" else "cancelling"
                for cell in value["cells"]:
                    if cell["status"] in ACTIVE and cell.get("job"):
                        try:
                            self.jobs.cancel(cell["job"])
                        except KeyError:
                            pass  # Identity was saved just before job submission.
                self._save(value)
            return self.get(identity)

    def resume(self, identity):
        with self.lock:
            if self.stop.is_set():
                raise ValueError("Workbench is shutting down")
            value = self.values[identity]
            if value["status"] not in ("interrupted", "cancelled"):
                raise ValueError("Only interrupted or cancelled evaluations can resume")
            if any(v["status"] in EVALUATION_ACTIVE for v in self.values.values()):
                raise ValueError("One evaluation is already active")
            value["status"] = "queued"
            self._save(value)
            self.executor.submit(self._run, identity)
            return self.get(identity)

    def _run(self, identity):
        value = self.values[identity]
        with self.lock:
            if value["status"] != "queued":
                return
            value["status"] = "running"
            self._save(value)
        for cell, planned in zip(value["cells"], value["plan"]["cells"]):
            if cell["status"] in ("succeeded", "failed"):
                continue
            with self.lock:
                if self.stop.is_set() or value["status"] != "running":
                    break
                existing = None
                if cell.get("job"):
                    try:
                        existing = self.jobs.get(cell["job"])
                    except KeyError:
                        pass
                if existing and existing["status"] in ("interrupted", "cancelled"):
                    if existing["id"] not in cell["attempts"]:
                        cell["attempts"].append(existing["id"])
                    existing = None
                job_id = uuid.uuid5(
                    uuid.UUID(identity),
                    f"{cell['policy']}/{cell['environment']}/{len(cell['attempts'])}",
                ).hex
                # Persist the identity before submission; a restart can find the exact job.
                if existing:
                    job_id = existing["id"]
                elif cell.get("job") and cell["job"] not in cell["attempts"]:
                    job_id = cell["job"]
                cell.update(job=job_id, status="queued", submitted=existing is not None)
                self._save(value)
            try:
                job = existing
                while job is None:
                    if self.stop.is_set() or value["status"] != "running":
                        break
                    try:
                        job = self.jobs.submit(planned["graph"], identity=job_id)
                    except QueueFull:
                        self.stop.wait(0.5)
                if job is None:
                    break
                with self.lock:
                    cell["submitted"] = True
                    self._save(value)
                while job["status"] in ACTIVE:
                    with self.lock:
                        cell["status"] = job["status"]
                        if self.stop.is_set() or value["status"] != "running":
                            self.jobs.cancel(job_id)
                        self._save(value)
                    self.stop.wait(0.5)
                    job = self.jobs.get(job_id)
                with self.lock:
                    if job_id not in cell["attempts"]:
                        cell["attempts"].append(job_id)
                    cell["status"] = job["status"]
                    folder = self.jobs.root / job_id
                    rollout = next(
                        n["id"] for n in planned["graph"]["nodes"] if n["type"] == "rollout"
                    )
                    source = folder / rollout / "run/summary.json"
                    summary = json.loads(source.read_text()) if source.is_file() else {}
                    episodes = summary.get("episodes", [])
                    expected_seeds = value["plan"]["specification"]["seeds"]
                    seeds = [e["seed"] for e in episodes]
                    if len(set(seeds)) != len(seeds) or set(seeds) - set(expected_seeds):
                        raise ValueError("Run summary contains duplicate or unexpected seeds")
                    cell["trials"] = [
                        {**e, "evaluation_scope": trial_scope(summary, e)} for e in episodes
                    ]
                    if job["status"] not in ("cancelled", "interrupted"):
                        for seed in expected_seeds:
                            if seed not in seeds:
                                cell["trials"].append(
                                    dict(
                                        seed=seed,
                                        success=None,
                                        error=job.get("error")
                                        or "Workflow produced no trial outcome",
                                        steps=0,
                                    )
                                )
                    cell["outcomes"] = outcome_counts(cell["trials"], len(expected_seeds))
                    if job["status"] == "succeeded" and any(t.get("error") for t in cell["trials"]):
                        message = "The workflow completed, but trial evidence is missing or contains execution errors"
                        cell.update(
                            status="failed", error=message, diagnostic=diagnose_failure(message)
                        )
                    if source.is_file():
                        cell["summary_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
                    if job.get("error"):
                        cell["error"] = job["error"]
                        logs = [folder / "run.log", *sorted(folder.glob("*/run/*-policy.log"))]
                        tails = []
                        for log in logs:
                            if log.is_file():
                                with log.open("rb") as stream:
                                    stream.seek(max(0, log.stat().st_size - 16000))
                                    tails.append(stream.read().decode(errors="replace"))
                        cell["diagnostic"] = diagnose_failure(
                            job["error"],
                            "\n".join(tails),
                        )
                    self._save(value)
            except Exception as error:
                with self.lock:
                    cell.update(
                        status="failed", error=str(error), diagnostic=diagnose_failure(error)
                    )
                    cell["trials"] = [
                        dict(seed=s, success=None, error=str(error), steps=0)
                        for s in value["plan"]["specification"]["seeds"]
                    ]
                    self._save(value)
        with self.lock:
            if value["status"] == "cancelling":
                value["status"] = "cancelled"
            elif value["status"] == "running":
                value["status"] = "interrupted" if self.stop.is_set() else "completed"
            self._save(value)

    def close(self):
        self.stop.set()
        self.executor.shutdown(wait=True)
