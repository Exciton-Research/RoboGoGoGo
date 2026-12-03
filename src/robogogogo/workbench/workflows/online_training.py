"""Persistent online-learning jobs; simulator and learner run outside the web server."""

import copy
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from robogogogo_sdk.online import training_request

from ..contracts import TaskConfig
from ..runtime_status import runtime_directory

ACTIVE = {"queued", "setting_up", "running", "cancelling", "exporting"}
# Published producer revision for standalone installations. Source workspaces
# use their matching sibling checkout directly.
ROBOPOLICY_SOURCE = (
    "git+https://github.com/RoboGoGoGo/RoboPolicy.git@cc94ab3d5b667b7bd1ce5f82415340eba178ecdc"
)


def atomic(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def metadata(path):
    if path.stat().st_size > 2_000_000:
        raise ValueError("Online job metadata exceeds 2 MB")
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError("Expected online job metadata")
    return value


class OnlineTrainingManager:
    def __init__(self, workspace, *, checkout=None):
        import fcntl

        self.workspace = Path(workspace).resolve()
        self.root = self.workspace / "learning"
        self.root.mkdir(parents=True, exist_ok=True)
        self.checkout = Path(checkout).resolve() if checkout else None
        self.lock = threading.RLock()
        self.closed = False
        self.values, self.processes, self.cancelled = {}, {}, set()
        self.lease = (self.root / ".manager.lock").open("a")
        try:
            fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.lease.close()
            raise RuntimeError(
                "Another server is managing online training in this workspace"
            ) from None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="online-training")
        for path in self.root.glob("*/status.json"):
            try:
                value = metadata(path)
                if value["id"] != path.parent.name or not re.fullmatch(
                    r"[0-9a-f]{32}", value["id"]
                ):
                    continue
                if value["status"] in ACTIVE:
                    value.update(
                        status="interrupted",
                        message="Server stopped; resume from the last complete checkpoint.",
                    )
                    atomic(path, value)
                self.values[value["id"]] = value
            except (OSError, ValueError, KeyError):
                continue

    def _save(self, value):
        atomic(self.root / value["id"] / "status.json", value)

    def list(self):
        with self.lock:
            return [
                self.get(v["id"])
                for v in sorted(self.values.values(), key=lambda x: x["created_at"], reverse=True)[
                    :100
                ]
            ]

    def metrics_path(self, identity):
        with self.lock:
            if identity not in self.values:
                raise KeyError("Learning run not found")
        folder = self.root / identity
        path = folder / "work/metrics.jsonl"
        if not folder.resolve().is_relative_to(
            self.root.resolve()
        ) or not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Metrics must remain inside the saved experiment")
        return path

    def get(self, identity, *, evidence=False):
        with self.lock:
            value = copy.deepcopy(self.values[identity])
        folder = self.root / identity
        progress = folder / "work/run.json"
        if progress.is_file():
            try:
                value["progress"] = metadata(progress)
            except (ValueError, OSError):
                pass
        value["can_resume"] = (folder / "work/latest.json").is_file() and value[
            "status"
        ] not in ACTIVE
        metrics = folder / "work/metrics.jsonl"
        value["metrics"] = []
        if metrics.is_file():
            with metrics.open("rb") as stream:
                stream.seek(max(0, metrics.stat().st_size - 100_000))
                lines = stream.read().decode(errors="replace").splitlines()[-100:]
            for line in lines:
                try:
                    value["metrics"].append(json.loads(line))
                except ValueError:
                    pass
        log = folder / "run.log"
        if log.is_file():
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 12000))
                value["log_tail"] = stream.read().decode(errors="replace")
        if evidence:
            value["evidence_warnings"] = []
            for label, filename in (
                ("baseline_evaluation", "baseline.json"),
                ("final_evaluation", "evaluation.json"),
            ):
                value[label] = None
                path = folder / "work" / filename
                if path.is_file():
                    try:
                        report = metadata(path)
                        trials = report["trials"]
                        seeds = report["requested_seeds"]
                        if (
                            report.get("schema") != "robopolicy-native-evaluation-v1"
                            or report.get("status") != "completed"
                            or not isinstance(trials, list)
                            or not trials
                            or seeds != value["request"]["eval_seeds"]
                            or len(trials) != len(seeds)
                            or sorted(t["seed"] for t in trials) != sorted(seeds)
                            or any(
                                t.get("status") != "completed" or type(t.get("success")) is not bool
                                for t in trials
                            )
                            or type(report["successes"]) is not int
                            or report["successes"] != sum(t["success"] for t in trials)
                            or type(report["mean_return"]) not in (int, float)
                            or not math.isfinite(report["mean_return"])
                        ):
                            raise ValueError("Incomplete native evaluation")
                        value[label] = {
                            "successes": report["successes"],
                            "trials": len(seeds),
                            "mean_return": report["mean_return"],
                            "seeds": seeds,
                        }
                    except (OSError, ValueError, KeyError, TypeError):
                        value["evidence_warnings"].append(
                            f"Could not read {filename}; the saved evaluation is missing valid complete evidence."
                        )
            value["checkpoint_steps"] = None
            latest_path = folder / "work/latest.json"
            if latest_path.is_file():
                try:
                    from robogogogo_sdk.model_releases import digest

                    latest = metadata(latest_path)
                    checkpoint = (folder / "work" / latest["checkpoint"]).resolve()
                    if not checkpoint.is_relative_to((folder / "work").resolve()):
                        raise ValueError("Invalid checkpoint path")
                    receipt = checkpoint / "checkpoint.json"
                    if digest(receipt) != latest["sha256"]:
                        raise ValueError("Checkpoint receipt changed")
                    steps = metadata(receipt)["steps"]
                    if type(steps) is not int or steps < 0:
                        raise ValueError("Invalid saved interaction count")
                    value["checkpoint_steps"] = steps
                except (OSError, ValueError, KeyError, TypeError):
                    value["can_resume"] = False
                    value["evidence_warnings"].append(
                        "The checkpoint receipt could not be verified. Inspect the training log before resuming."
                    )
        return value

    def submit(self, value, *, resume_from=None):
        allowed = {
            "algorithm",
            "planner",
            "environment",
            "preset",
            "steps",
            "workers",
            "seed",
            "eval_seeds",
            "her",
            "normalize",
            "learning_starts",
            "eval_every",
            "checkpoint_every",
            "batch_size",
            "buffer_size",
            "net_arch",
            "learning_rate",
            "gamma",
            "tau",
            "gradient_steps",
            "device",
            "threads",
        }
        if not isinstance(value, dict) or set(value) - allowed:
            raise ValueError("Unknown online training settings")
        value = copy.deepcopy(value)
        if "preset" in value:
            from .graph import presets

            preset_id = value.pop("preset")
            rows = [p for p in presets() if p["id"] == preset_id]
            if len(rows) != 1:
                raise ValueError("Choose an existing manipulation scene")
            if "environment" in value:
                raise ValueError("Choose a preset or a configuration")
            value["environment"] = rows[0]["config"]
        config = TaskConfig.from_dict(value.pop("environment"))
        algorithm = value.pop("algorithm", "sac")
        if algorithm == "tdmpc2":
            from robogogogo_sdk.model_based import training_request as model_request

            options = model_request(config.to_dict(), **value)
        elif algorithm == "sac":
            options = training_request(config.to_dict(), **value)
        else:
            raise ValueError("Choose SAC or TD-MPC2")
        if options.get("her") and not config.task.startswith(("Fetch", "Hand")):
            raise ValueError("HER requires a native Fetch/ShadowHand goal task")
        if config.kwargs.get("policy_profile"):
            raise ValueError("Choose a native scene without a pretrained controller override")
        identity = uuid.uuid4().hex
        with self.lock:
            if self.closed:
                raise ValueError("Workbench is closing")
            if sum(v["status"] in ACTIVE for v in self.values.values()) >= 4:
                raise ValueError("Four learning runs are queued; wait or cancel a run")
            folder = self.root / identity
            folder.mkdir()
            atomic(folder / "request.json", options)
            status = {
                "id": identity,
                "status": "queued",
                "message": "Waiting for the online learning worker",
                "created_at": time.time(),
                "request": options,
                "resume_from": resume_from,
                "error": None,
            }
            self.values[identity] = status
            self._save(status)
            self.executor.submit(self._run, identity)
        return self.get(identity)

    def cancel(self, identity):
        with self.lock:
            value = self.values[identity]
            if value["status"] in ACTIVE:
                self.cancelled.add(identity)
                value["status"] = "cancelled" if value["status"] == "queued" else "cancelling"
                value["message"] = "Saving the last complete learner checkpoint before stopping"
                self._save(value)
        return self.get(identity)

    def resume(self, identity, steps):
        previous = self.get(identity)
        if not previous["can_resume"]:
            raise ValueError("This run has no complete checkpoint to resume")
        latest = metadata(self.root / identity / "work/latest.json")
        checkpoint = (self.root / identity / "work" / latest["checkpoint"]).resolve()
        if not checkpoint.is_relative_to(self.root / identity / "work"):
            raise ValueError("Invalid checkpoint path")
        from robogogogo_sdk.model_releases import digest

        if digest(checkpoint / "checkpoint.json") != latest.get("sha256"):
            raise ValueError("Saved checkpoint receipt changed")
        saved = metadata(checkpoint / "checkpoint.json")
        if type(steps) is not int or steps <= saved["steps"]:
            raise ValueError("Resume target must exceed saved interaction steps")
        request = copy.deepcopy(previous["request"])
        request.pop("schema")
        request["steps"] = steps
        return self.submit(request, resume_from=identity)

    def _phase(self, identity, status, message):
        with self.lock:
            value = self.values[identity]
            value.update(status=status, message=message)
            self._save(value)

    def _command(self, identity, command, environment):
        folder = self.root / identity
        with (folder / "run.log").open("ab") as log:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
                start_new_session=True,
            )
            with self.lock:
                self.processes[identity] = process
            stopping = None
            try:
                while process.poll() is None:
                    if identity in self.cancelled:
                        if stopping is None:
                            process.send_signal(signal.SIGTERM)
                            stopping = time.monotonic()
                        elif time.monotonic() - stopping > 20:
                            try:
                                os.killpg(process.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                    time.sleep(0.2)
                if identity in self.cancelled:
                    # Installers can have descendants even when their parent exits.
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    raise InterruptedError(
                        "Online training cancelled; complete checkpoints are retained"
                    )
                if process.returncode:
                    raise RuntimeError(
                        f"Online worker exited {process.returncode}; inspect the run log"
                    )
            finally:
                with self.lock:
                    self.processes.pop(identity, None)

    def _run(self, identity):
        folder = self.root / identity
        try:
            if identity in self.cancelled:
                return
            self._phase(
                identity,
                "setting_up",
                "Preparing the separate online-RL runtime; existing simulator/model environments are preserved",
            )
            algorithm = self.values[identity]["request"]["algorithm"]
            profile = "online-model-based" if algorithm == "tdmpc2" else "online-rl"
            runtime = runtime_directory(self.workspace, profile)
            python = runtime / "bin/python"
            environment = {
                **os.environ,
                "PYTHONUNBUFFERED": "1",
                "MUJOCO_GL": "egl",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            }
            if self.checkout:
                environment["ROBOGOGOGO_PACKAGE_SOURCE"] = self.checkout.as_uri()
            self._command(
                identity,
                [
                    sys.executable,
                    "-m",
                    "robogogogo.workbench.workflows.environment",
                    profile,
                    str(runtime),
                ],
                environment,
            )
            source = os.environ.get("ROBOGOGOGO_ROBOPOLICY_SOURCE")
            sibling = self.checkout.parent / "robopolicy" if self.checkout else None
            if source is None:
                source = (
                    sibling.as_uri()
                    if sibling and (sibling / "pyproject.toml").is_file()
                    else ROBOPOLICY_SOURCE
                )
            uv = Path(sys.executable).parent / "uv"
            self._command(
                identity,
                [
                    str(uv),
                    "pip",
                    "install",
                    "--python",
                    str(python),
                    f"robopolicy[{'model-based' if algorithm == 'tdmpc2' else 'online'}] @ {source}",
                    *(
                        ["--reinstall-package", "robopolicy"]
                        if source.startswith("file://")
                        else []
                    ),
                ],
                environment,
            )
            self._command(identity, [str(uv), "pip", "check", "--python", str(python)], environment)
            self._phase(
                identity,
                "running",
                "Learning from native simulator interaction; no demonstration dataset required",
            )
            command = [
                str(python),
                "-m",
                "robopolicy.model_based" if algorithm == "tdmpc2" else "robopolicy.online",
                "--request",
                str(folder / "request.json"),
                "--output",
                str(folder / "work"),
            ]
            parent = self.values[identity].get("resume_from")
            if parent:
                command += ["--resume", str(self.root / parent / "work")]
            self._command(identity, command, environment)
            if metadata(folder / "work/run.json")["status"] != "completed":
                raise RuntimeError(
                    "Learner did not complete; inspect the retained checkpoint and log"
                )
            self._phase(
                identity,
                "exporting",
                "Preparing the exact trained actor, native environment binding and independent evaluation",
            )
            release = self.workspace / "models/local" / f"online-{identity}" / "0.1.0"
            self._command(
                identity,
                [
                    str(python),
                    "-m",
                    "robopolicy",
                    "release",
                    "prepare",
                    "--artifact",
                    str(folder / "work"),
                    "--evidence",
                    str(folder / "work/evaluation.json"),
                    "--output",
                    str(release),
                    "--model-id",
                    f"online-{identity}",
                    "--version",
                    "0.1.0",
                    "--license",
                    "apache-2.0",
                ],
                environment,
            )
            self._phase(
                identity,
                "completed",
                "Training completed; inspect native task success before judging policy competence",
            )
        except InterruptedError as error:
            self._phase(identity, "cancelled", str(error))
        except Exception as error:
            with self.lock:
                value = self.values[identity]
                value.update(
                    status="failed",
                    error=str(error),
                    message="Learning stopped; logs and complete checkpoints are preserved",
                )
                self._save(value)

    def workflow(self, identity):
        run = self.get(identity, evidence=True)
        if run["status"] != "completed":
            if run["status"] in ACTIVE or run.get("checkpoint_steps") is None:
                raise ValueError(
                    "Stop training and wait for a verified complete checkpoint before testing it"
                )
            from .online_checkpoints import checkpoint_workflow

            profile = (
                "online-model-based" if run["request"].get("algorithm") == "tdmpc2" else "online-rl"
            )
            return checkpoint_workflow(
                self.root / identity / "work",
                run["request"],
                runtime_directory(self.workspace, profile) / "bin/python",
                identity,
            )
        from .model_releases import compose_import, inspect_release

        folder = self.workspace / "models/local" / f"online-{identity}" / "0.1.0"
        return compose_import(
            self.workspace,
            inspect_release({"source": "local", "checkpoint": str(folder), "max_gb": 2}),
        )

    def physical_evaluation(self, identity):
        from robogogogo_sdk.physics import evaluation_cases

        run = self.get(identity)
        workflow = self.workflow(identity)["graph"]
        config = next(
            node["parameters"]["config"] for node in workflow["nodes"] if node["type"] == "task"
        )
        cases = evaluation_cases(config)
        environments = []
        for case in cases:
            case["config"]["cameras"] = []
            environments.append({"id": case["name"], "parameters": {"config": case["config"]}})
        return {
            "schema": "robogogogo-evaluation-v1",
            "name": f"Physical conditions · {run['request']['environment']['robots'][0]}",
            "steps": run["request"]["environment"].get("max_steps", 400),
            "seeds": [300000, 300001, 300002],
            "environments": environments,
            "policies": [{"id": "trained-actor", "graph": workflow}],
        }

    def close(self):
        with self.lock:
            self.closed = True
            for identity, value in self.values.items():
                if value["status"] in ACTIVE:
                    self.cancel(identity)
        self.executor.shutdown(wait=True)
        self.lease.close()
