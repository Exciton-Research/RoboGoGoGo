"""Persistent local jobs, isolated simulator processes, and artifact provenance."""

import copy
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from importlib.resources import files
from pathlib import Path

from ..episodes import Episode
from ..report import create_report
from ..runtime_status import RUNTIMES as RUNTIMES
from ..runtime_status import (
    inspect_runtime,
    read_receipt,
    runtime_directory,
    runtime_inventory,
    runtime_python,
)
from .graph import task_config, validate_graph

ACTIVE = {"queued", "running"}
COMMAND_POLL_SECONDS = 1
HEARTBEAT_SECONDS = 10


def task_runtime(config):
    if config.task.startswith("robogogogo.environments.sb3_panda:"):
        return "sb3-panda"
    if config.task.startswith("robogogogo.environments.robomimic:"):
        return "robomimic"
    if config.kwargs.get("policy_profile") == "diffusion-toolhang":
        return "diffusion-toolhang"
    return (
        "ufactory"
        if config.task.startswith("robogogogo.environments.ufactory:")
        else config.backend
    )


class Cancelled(Exception):
    pass


class QueueFull(ValueError):
    pass


class JobManager:
    def __init__(self, root, *, checkout=None):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.checkout = Path(checkout).resolve() if checkout else None
        # Editable checkouts can expose src/*.egg-info before their installed
        # dist-info, hiding direct_url.json. The explicit checkout is authoritative.
        self.package_source = self.checkout.as_uri() if self.checkout else None
        if not self.checkout:
            import shutil
            from importlib import metadata
            from urllib.parse import unquote, urlparse

            direct = metadata.distribution("robogogogo").read_text("direct_url.json")
            if direct:
                origin = json.loads(direct)
                parsed = urlparse(origin["url"])
                source = Path(unquote(parsed.path))
                if parsed.scheme == "file" and source.suffix == ".whl":
                    cached = self.root.parent / "packages" / source.name
                    cached.parent.mkdir(exist_ok=True)
                    if source.is_file() and source.resolve() != cached.resolve():
                        shutil.copy2(source, cached)
                    if cached.is_file():
                        self.package_source = cached.as_uri()
        self.lock = threading.RLock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="workbench")
        self.jobs, self.cancelled, self.processes = {}, set(), {}
        self.closed = False
        # A second server must not overwrite the first server's running jobs.
        import fcntl

        self.lease = (self.root / ".server.lock").open("a")
        try:
            fcntl.flock(self.lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.lease.close()
            self.executor.shutdown(wait=False)
            raise RuntimeError("A workbench is already using this workspace") from None
        for path in sorted(self.root.glob("*/job.json")):
            try:
                job = json.loads(path.read_text())
                if job["id"] != path.parent.name or uuid.UUID(job["id"]).hex != job["id"]:
                    continue
                interrupted = job["status"] in ACTIVE
                if interrupted:
                    job["status"], job["error"] = (
                        "interrupted",
                        "The workbench stopped before this run finished. Run the workflow again.",
                    )
                    for node in job["nodes"].values():
                        if node["status"] in ACTIVE:
                            node["status"] = "interrupted"
                self.jobs[job["id"]] = job
                if interrupted:
                    self._save(job)
            except (ValueError, KeyError, OSError):
                continue

    def _save(self, job):
        directory = self.root / job["id"]
        directory.mkdir(exist_ok=True)
        temp = directory / "job.json.tmp"
        temp.write_text(json.dumps(job, indent=2, allow_nan=False) + "\n")
        temp.replace(directory / "job.json")

    def list(self):
        with self.lock:
            return [
                copy.deepcopy(job)
                for job in sorted(self.jobs.values(), key=lambda j: j["created_at"], reverse=True)[
                    :100
                ]
            ]

    def get(self, identity):
        with self.lock:
            if identity not in self.jobs:
                raise KeyError("Run not found")
            return copy.deepcopy(self.jobs[identity])

    def submit(self, graph, *, identity=None):
        graph, order = validate_graph(graph)
        for label in ("package_lock", "settings_lock"):
            if graph.get(label) is not None:
                from ...packages.store import PackageStore

                PackageStore(self.root.parent).verify_lock(graph[label])
        if identity is not None and (
            not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{32}", identity)
        ):
            raise ValueError("Job identity must be a lowercase UUID hex string")
        from .connections import Connections

        connections = Connections(self.root.parent / "settings/connections.json")
        for node in graph["nodes"]:
            if (
                node["type"] == "planner"
                and node["parameters"].get("provider", "manual") != "manual"
            ):
                parameters = node["parameters"]
                connection = connections.get(parameters["provider"])
                if not connection["key"] or not (parameters.get("model") or connection["model"]):
                    raise ValueError(
                        "Configure the planner key and model in Settings → Connections before running; no environments or models were installed"
                    )
        with self.lock:
            if self.closed:
                raise RuntimeError("Workbench is shutting down")
            if identity in self.jobs:
                if self.jobs[identity]["graph"] != graph:
                    raise ValueError("Job identity already belongs to another workflow")
                return copy.deepcopy(self.jobs[identity])
            if sum(job["status"] in ACTIVE for job in self.jobs.values()) >= 8:
                raise QueueFull("Eight workflows are queued; wait for one to finish")
            identity = identity or uuid.uuid4().hex
            job = dict(
                id=identity,
                name=graph["name"],
                graph=graph,
                status="queued",
                error=None,
                created_at=time.time(),
                finished_at=None,
                nodes={
                    node["id"]: dict(status="queued", message="Waiting", artifacts=[])
                    for node in graph["nodes"]
                },
            )
            self.jobs[identity] = job
            self._save(job)
            self.executor.submit(self._run, identity, graph, order)
            return copy.deepcopy(job)

    def cancel(self, identity):
        with self.lock:
            job = self.jobs[identity]
            if job["status"] in ACTIVE:
                self.cancelled.add(identity)
                process = self.processes.get(identity)
                if process is not None:
                    self._kill(process)
            return copy.deepcopy(job)

    @staticmethod
    def _kill(process):
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        except ProcessLookupError:
            pass

    def _check_cancelled(self, identity):
        if identity in self.cancelled:
            raise Cancelled("Run cancelled")

    def _update(self, identity, node, **values):
        with self.lock:
            self.jobs[identity]["nodes"][node].update(values)
            self._save(self.jobs[identity])

    def _command(self, identity, node, command, message):
        self._check_cancelled(identity)
        self._update(identity, node, message=message, phase_started_at=time.time(), progress=None)
        directory = self.root / identity
        env = os.environ.copy()
        env.update(
            PYTHON=sys.executable,
            PYTHONUNBUFFERED="1",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            NUMBA_NUM_THREADS="1",
            HF_HOME=str(self.root / "huggingface"),
            ROBOGOGOGO_ASSET_DIR=str(self.root.parent / "assets"),
            ROBOGOGOGO_PANDA_ASSETS=str(self.root.parent / "assets/panda"),
            TMPDIR=str(self.root / "tmp"),
            UV_CACHE_DIR=str(self.root.parent / "uv-cache"),
            UV_PYTHON_INSTALL_DIR=str(self.root.parent / "python"),
            NUMBA_CACHE_DIR=str(self.root / "numba-cache"),
            TORCHINDUCTOR_CACHE_DIR=str(self.root / "torchinductor-cache"),
            TRITON_CACHE_DIR=str(self.root / "triton-cache"),
        )
        libero_assets = self.root.parent / "assets/libero"
        legacy_assets = self.checkout / "runs/workbench/libero-assets" if self.checkout else None
        if not libero_assets.exists() and legacy_assets and legacy_assets.is_dir():
            libero_assets = legacy_assets
        if "LIBERO_CONFIG_PATH" not in env:
            env["LIBERO_CONFIG_PATH"] = str(self.root.parent / "assets/libero-config")
            env["ROBOGOGOGO_MANAGED_LIBERO_CONFIG"] = "1"
        env.setdefault("ROBOGOGOGO_LIBERO_ASSETS", str(libero_assets))
        if self.checkout:
            env["PYTHONPATH"] = str(self.checkout / "src") + (
                os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
            )
        if self.package_source:
            env["ROBOGOGOGO_PACKAGE_SOURCE"] = self.package_source
        if not self.checkout:
            env.update(
                MS_ASSET_DIR=str(self.root.parent / "assets/maniskill"),
            )
        if sys.platform.startswith("linux"):
            env.setdefault("MUJOCO_GL", "egl")
        Path(env["TMPDIR"]).mkdir(exist_ok=True)
        with (directory / "run.log").open("a") as log:
            log.write(f"\n{message}\n")
            log.flush()
            with self.lock:
                self._check_cancelled(identity)
                process = subprocess.Popen(
                    command,
                    cwd=self.checkout or Path.cwd(),
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                self.processes[identity] = process
            try:
                started = last_heartbeat = time.monotonic()
                kind = next(
                    item["type"]
                    for item in self.jobs[identity]["graph"]["nodes"]
                    if item["id"] == node
                )
                progress_path = (
                    directory
                    / node
                    / {"task": "scene.json", "model": "model.progress.json"}.get(
                        kind, "run/live.json"
                    )
                )
                progress_stamp = None

                def refresh_progress():
                    nonlocal progress_stamp
                    try:
                        stat = progress_path.stat()
                        if stat.st_mtime_ns != progress_stamp and stat.st_size < 8_000_000:
                            packet = json.loads(progress_path.read_text())
                            progress = {
                                key: packet.get(key)
                                for key in (
                                    "phase",
                                    "step",
                                    "max_steps",
                                    "seed",
                                    "simulation_time",
                                    "instruction",
                                    "bytes_on_disk",
                                    "approximate_bytes",
                                )
                            }
                            self._update(identity, node, progress=progress)
                            progress_stamp = stat.st_mtime_ns
                    except (OSError, ValueError):
                        pass

                while True:
                    try:
                        code = process.wait(timeout=COMMAND_POLL_SECONDS)
                        refresh_progress()
                        break
                    except subprocess.TimeoutExpired:
                        self._check_cancelled(identity)
                        refresh_progress()
                        now = time.monotonic()
                        if now - last_heartbeat >= HEARTBEAT_SECONDS:
                            log.write(
                                f"\n[status] Process still running ({int(now - started)}s): {message}\n"
                            )
                            log.flush()
                            self._update(identity, node, heartbeat_at=time.time())
                            last_heartbeat = now
            finally:
                with self.lock:
                    self.processes.pop(identity, None)
        self._check_cancelled(identity)
        if code:
            with (directory / "run.log").open("rb") as failure_log:
                failure_log.seek(max(0, failure_log.seek(0, 2) - 16_000))
                tail_text = failure_log.read().decode(errors="replace")
                tail = tail_text.lower()
            if "disk quota exceeded" in tail or "no space left on device" in tail:
                raise RuntimeError(
                    "Local storage quota or disk space was exhausted during setup/run. "
                    "Free space in the workbench workspace or choose --workspace on a larger disk, "
                    "then retry. Open the run log for details."
                )
            causes = re.findall(
                r"^(?:FileNotFoundError|ModuleNotFoundError|ImportError|ValueError|RuntimeError|OSError): ([^\r\n]+)",
                tail_text,
                re.MULTILINE,
            )
            detail = (" " + causes[-1][:500] + ".") if causes else ""
            raise RuntimeError(
                f"{message} failed (exit {code}).{detail} Open the run log for details."
            )

    def python(self, backend):
        if backend not in RUNTIMES:
            from ..backends import environment_plugins

            if backend not in environment_plugins():
                raise ValueError(f"Install the environment adapter for backend: {backend}")
            return sys.executable
        return runtime_python(self.root.parent, self.checkout, backend)[0]

    def _ready(self, backend, *, identity=None, node=None):
        if identity is None:
            inspection = inspect_runtime(self.python(backend), backend)
        else:
            # UI inventory uses short probes. Workflow checks run in a cancellable
            # worker with heartbeats and enough time for a busy filesystem.
            output = self.root / identity / node / f"runtime-{backend}-inspection.json"
            self._command(
                identity,
                node,
                [
                    sys.executable,
                    "-m",
                    "robogogogo.workbench.workflows.runtime_check",
                    "--python",
                    self.python(backend),
                    "--runtime",
                    backend,
                    "--output",
                    str(output),
                ],
                f"Checking {backend} environment; reusing installed packages",
            )
            inspection = json.loads(output.read_text())
        if inspection.get("state") == "probe_timeout":
            # An unknown readiness result is not evidence of a missing package.
            raise RuntimeError(inspection["message"])
        return inspection["installed"]

    def runtimes(self):
        return runtime_inventory(self.root.parent, self.checkout)

    def _ensure_runtime(self, identity, node, backend):
        if backend not in RUNTIMES:
            from ..backends import providers

            provider = providers().get(backend)
            if provider is None or provider["kind"] != "plugin":
                raise ValueError(f"Install the environment adapter for backend: {backend}")
            path = self.root / identity / node / "environment-plugin.json"
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"backend": backend, **provider}, indent=2))
                self._artifact(identity, node, path, "Installed environment adapter", "json")
            return
        if not self._ready(backend, identity=identity, node=node):
            if backend == "raisim":
                from ..raisim_backend import SETUP_MESSAGE

                raise RuntimeError(SETUP_MESSAGE)
            self._command(
                identity,
                node,
                [
                    sys.executable,
                    "-m",
                    "robogogogo.workbench.workflows.environment",
                    backend,
                    str(runtime_directory(self.root.parent, backend)),
                ],
                f"Installing {backend} in a managed local environment; first setup may take several minutes",
            )
            if not self._ready(backend, identity=identity, node=node):
                raise RuntimeError(
                    "Runtime setup did not finish successfully. Rerun the workflow to repair it; inspect the setup log for details."
                )
        receipt = read_receipt(self.python(backend))
        if receipt is not None:
            path = self.root / identity / node / f"runtime-{backend}.json"
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(receipt, indent=2))
                self._artifact(
                    identity, node, path, f"{backend} runtime versions and checks", "json"
                )

    def _assets(self, identity, node, config):
        if config.backend not in ("libero", "maniskill", "robocasa"):
            return
        # Query native paths in the isolated environment; no simulator imports in the UI server.
        command = [
            self.python(task_runtime(config)),
            "-m",
            "robogogogo.workbench.workflows.prepare",
            config.backend,
        ]
        if config.backend == "maniskill":
            command += [*config.robots, "--task", config.task]
        self._command(
            identity,
            node,
            command,
            f"Preparing {config.backend} assets; existing downloads are reused",
        )

    def _artifact(self, identity, node, path, label, kind):
        relative = Path(path).resolve().relative_to(self.root / identity).as_posix()
        item = dict(
            label=label,
            kind=kind,
            path=relative,
            url=f"/api/workbench/jobs/{identity}/artifacts/{relative}",
        )
        with self.lock:
            self.jobs[identity]["nodes"][node]["artifacts"].append(item)
            self._save(self.jobs[identity])
        return item

    def _release(self, identity, node, parameters, folder):
        from .model_releases import cache_folder, verify

        request = folder / "release-request.json"
        request.write_text(json.dumps(parameters))
        self._command(
            identity,
            node,
            [
                sys.executable,
                "-m",
                "robogogogo.workbench.workflows.model_releases",
                "--request",
                str(request),
                "--workspace",
                str(self.root.parent),
            ],
            "Downloading and verifying model release; progress is recorded in the log",
        )
        target = cache_folder(self.root.parent, parameters)
        release = verify(target, parameters["release_sha256"])
        receipt = folder / "model-release.json"
        receipt.write_text(
            json.dumps({"path": str(target), "manifest": release, "source": parameters}, indent=2)
        )
        self._artifact(identity, node, receipt, "Verified model release and local path", "json")
        return target

    def _execute(self, identity, node, inputs, folder):
        kind, params = node["type"], node["parameters"]
        nid = node["id"]
        if kind == "planner":
            from .connections import Connections

            provider = params.get("provider", "manual")
            if (
                provider != "manual"
                and not Connections(self.root.parent / "settings/connections.json").get(provider)[
                    "key"
                ]
            ):
                raise ValueError("Configure the planner provider in Settings → Connections")
            scene = (
                json.loads(Path(inputs["scene"]).read_text())
                if inputs.get("scene") and params.get("images")
                else {}
            )
            request = {
                "parameters": params,
                "goal": inputs["goal"],
                "task": inputs["task"].to_dict() if inputs.get("task") else {},
                "scene": scene,
            }
            request_path = folder / "request.json"
            request_path.write_text(json.dumps(request))
            plan_path = folder / "plan.json"
            self._command(
                identity,
                nid,
                [
                    sys.executable,
                    "-m",
                    "robogogogo.workbench.workflows.planning",
                    "--request",
                    str(request_path),
                    "--connections",
                    str(self.root.parent / "settings/connections.json"),
                    "--output",
                    str(plan_path),
                ],
                f"Planning robot instructions with {provider}",
            )
            self._artifact(identity, nid, plan_path, "Instruction plan and usage", "json")
            return {"plan": json.loads(plan_path.read_text())}
        if kind == "goal":
            return {"goal": params["text"].strip()}
        if kind == "task":
            online = params.get("native_policy_adapter")
            if params.get("model_release"):
                release_folder = self._release(identity, nid, params["model_release"], folder)
                online = json.loads((release_folder / "workbench.json").read_text()).get("adapter")
            config = task_config(params)
            runtime = {"sb3-online": "online-rl", "tdmpc2-native": "online-model-based"}.get(
                online, task_runtime(config)
            )
            self._ensure_runtime(identity, nid, runtime)
            self._assets(identity, nid, config)
            task_path = folder / "task.json"
            task_path.write_text(json.dumps(config.to_dict(), indent=2))
            scene_path = folder / "scene.json"
            self._command(
                identity,
                nid,
                [
                    self.python(runtime),
                    "-m",
                    "robogogogo.workbench.workflows.scene",
                    "--config",
                    str(task_path),
                    "--output",
                    str(scene_path),
                    "--seed",
                    str(node.get("preview_seed", 0)),
                ],
                f"Creating {', '.join(config.robots) or config.backend} in {config.task}",
            )
            return {"task": config, "scene": scene_path}
        if kind == "viewer":
            self._artifact(identity, nid, inputs["scene"], "Robot environment", "scene")
            return {"viewer": inputs["scene"]}
        if kind == "model":
            from .models import recipe

            item = recipe(params)
            runtime = (
                "vla-lerobot-cpu"
                if item["runtime"] == "vla-lerobot" and params.get("device", "cuda") == "cpu"
                else item["runtime"]
            )
            if params.get("device", "cuda") == "cuda" and sys.platform != "linux":
                raise ValueError(
                    "This CUDA model recipe requires a Linux NVIDIA GPU host; select CPU or connect to a GPU server"
                )
            self._ensure_runtime(identity, nid, runtime)
            if params.get("device", "cuda") == "cuda":
                self._command(
                    identity,
                    nid,
                    [
                        self.python(runtime),
                        "-c",
                        "import torch; assert torch.cuda.is_available(), 'CUDA is unavailable: select CPU or use a compatible NVIDIA GPU host'; print(torch.cuda.get_device_name(0))",
                    ],
                    "Checking local CUDA availability before downloading model weights",
                )
            parameters_path = folder / "parameters.json"
            parameters_path.write_text(json.dumps(params))
            manifest_path = folder / "model.json"
            self._command(
                identity,
                nid,
                [
                    self.python(runtime),
                    "-m",
                    "robogogogo.workbench.workflows.model_download",
                    "--parameters",
                    str(parameters_path),
                    "--cache",
                    str(self.root.parent / "models"),
                    "--output",
                    str(manifest_path),
                ],
                f"Loading {item['name']} · first download approximately {item['approximate_download_gb']} GB",
            )
            value = json.loads(manifest_path.read_text())
            self._artifact(identity, nid, manifest_path, "Model provenance", "json")
            return {"model": {**value, "device": params.get("device", "cuda"), "runtime": runtime}}
        if kind == "adapter":
            from .models import validate_pair

            model, config = inputs["model"], inputs["task"]
            validate_pair(
                {
                    **model["recipe"],
                    "experimental_transfer": bool(params.get("experimental_transfer")),
                },
                config,
            )
            return {
                "policy": dict(
                    kind=model["recipe"]["runtime"]
                    if model["recipe"]["runtime"]
                    in ("openvla", "ufactory", "diffusion-toolhang", "sb3-panda")
                    else "recipe",
                    recipe=model["recipe"].get("base_recipe", model["recipe"]["id"]),
                    experimental_transfer=bool(params.get("experimental_transfer")),
                    runtime=model.get("runtime", model["recipe"]["runtime"]),
                    checkpoint=model["checkpoint"],
                    revision=model["recipe"]["revision"],
                    device=model["device"],
                    instruction=inputs.get("goal", params.get("instruction", "")),
                    plan=inputs.get("plan"),
                )
            }
        if kind == "policy":
            if params.get("kind") == "release":
                target = self._release(identity, nid, params, folder)
                from robogogogo_sdk.model_releases import supported_binding

                binding = json.loads((target / "workbench.json").read_text())
                descriptor = json.loads((target / "external-checkpoint.json").read_text())
                manifest = json.loads((target / "release.json").read_text())
                if not supported_binding(
                    binding, descriptor, manifest["files"], platform_version="0.23.0"
                ):
                    raise ValueError("Model release has no supported execution binding")
                return {
                    "policy": {
                        "kind": "release",
                        "checkpoint": str(target),
                        "release_sha256": params["release_sha256"],
                        "instruction": inputs.get("goal", ""),
                        "adapter": binding["adapter"],
                        "timeout": 600 if binding["adapter"] == "lerobot-libero" else 120,
                    }
                }
            return {
                "policy": {
                    **params,
                    **({"instruction": inputs["goal"]} if "goal" in inputs else {}),
                    **({"plan": inputs["plan"]} if "plan" in inputs else {}),
                }
            }
        if kind == "selection":
            from .selections import Selections

            selections = Selections(self)
            manifest = selections.get(params["selection"])
            path = folder / "selection.json"
            path.write_text(json.dumps(manifest, indent=2))
            self._artifact(identity, nid, path, "Dataset selection provenance", "json")
            return {"episodes": selections.paths(params["selection"])}
        if kind == "sample":
            output = folder / "run"
            output.mkdir()
            archive = output / (
                "recorded-openvla.zip" if params.get("sample") == "openvla" else "recorded-ur5e.zip"
            )
            sample_name = (
                "openvla-sample.zip" if params.get("sample") == "openvla" else "sample.zip"
            )
            archive.write_bytes(files(__package__).joinpath(sample_name).read_bytes())
            episode = Episode(archive)
            from ..live import ScenePublisher

            ScenePublisher(folder / "scene.json").publish(
                episode.spec,
                episode.observation(0),
                phase="recorded",
                seed=episode.manifest["seed"],
                force=True,
            )
            row = dict(
                task=episode.spec.config.task,
                backend=episode.spec.config.backend,
                robots=list(episode.spec.config.robots),
                seed=episode.manifest["seed"],
                episode=archive.name,
                steps=episode.steps,
                success=episode.summary()["success"],
                status="recorded",
                error=None,
            )
            (output / "summary.json").write_text(
                json.dumps(
                    dict(
                        episodes=[row],
                        completed=1,
                        errors=0,
                        success_rate=None,
                        source="bundled recorded sample",
                    )
                )
            )
            self._artifact(identity, nid, archive, "Recorded episode", "episode")
            return dict(run=output, episodes=[archive])
        if kind == "rollout":
            config, policy = inputs["task"], inputs["policy"]
            runtime = {"sb3-online": "online-rl", "tdmpc2-native": "online-model-based"}.get(
                policy.get("adapter"), task_runtime(config)
            )
            self._ensure_runtime(identity, nid, runtime)
            self._assets(identity, nid, config)
            path = folder / "task.json"
            path.write_text(json.dumps(config.to_dict(), indent=2))
            output = folder / "run"
            command = [
                self.python(runtime),
                "-m",
                "robogogogo.workbench",
                "run",
                "--config",
                str(path),
                "--output",
                str(output),
                "--max-steps",
                str(params["steps"]),
                "--live-output",
                str(output / "live.json"),
            ]
            for seed in params["seeds"]:
                command += ["--seed", str(seed)]
            command += ["--policy-timeout", str(policy.get("timeout", 600))]
            if policy.get("instruction"):
                command += [f"--instruction={policy['instruction']}"]
            if policy.get("plan"):
                plan_path = folder / "plan.json"
                plan_path.write_text(json.dumps(policy["plan"], indent=2))
                command += ["--plan", str(plan_path)]
            if policy["kind"] == "release":
                if policy.get("adapter") in {"sb3-online", "tdmpc2-native"}:
                    self._ensure_runtime(identity, nid, runtime)
                    command += [
                        "--policy-command",
                        self.python(runtime),
                        "-m",
                        "robogogogo.workbench.model_based_policy"
                        if policy["adapter"] == "tdmpc2-native"
                        else "robogogogo.workbench.sac_policy",
                        "--checkpoint",
                        policy["checkpoint"],
                        "--release-sha256",
                        policy["release_sha256"],
                    ]
                elif policy.get("adapter") == "lerobot-libero":
                    self._ensure_runtime(identity, nid, "pi05-lerobot")
                    command += [
                        "--policy-command",
                        self.python("pi05-lerobot"),
                        "-m",
                        "robogogogo.workbench.recipe_policy",
                        "--checkpoint",
                        policy["checkpoint"],
                        "--recipe",
                        "pi05-libero",
                        "--device",
                        "cuda",
                        "--release-sha256",
                        policy["release_sha256"],
                    ]
                else:
                    self._ensure_runtime(identity, nid, "robomimic")
                    command += [
                        "--policy-command",
                        self.python("robomimic"),
                        "-m",
                        "robogogogo.workbench.robomimic_policy",
                        "--artifact",
                        policy["checkpoint"],
                        "--manifest-sha256",
                        policy["release_sha256"],
                    ]
            elif policy["kind"] == "diffusion-toolhang":
                command += [
                    "--policy-command",
                    self.python("diffusion-toolhang"),
                    "-m",
                    "robogogogo.workbench.diffusion_toolhang",
                    "--checkpoint",
                    policy["checkpoint"],
                ]
            elif policy["kind"] == "sb3-panda":
                command += [
                    "--policy-command",
                    self.python("sb3-panda"),
                    "-m",
                    "robogogogo.workbench.sb3_panda",
                    "--checkpoint",
                    policy["checkpoint"],
                ]
            elif policy["kind"] == "ufactory":
                command += [
                    "--policy-command",
                    self.python("ufactory"),
                    "-m",
                    "robogogogo.workbench.ufactory_policy",
                    "--checkpoint",
                    policy["checkpoint"],
                ]
            elif policy["kind"] == "recipe":
                self._ensure_runtime(identity, nid, policy.get("runtime", "vla-lerobot"))
                command += [
                    "--policy-command",
                    self.python(policy.get("runtime", "vla-lerobot")),
                    "-m",
                    "robogogogo.workbench.recipe_policy",
                    "--checkpoint",
                    policy["checkpoint"],
                    "--recipe",
                    policy["recipe"],
                    "--device",
                    policy["device"],
                ]
                if policy.get("experimental_transfer"):
                    command += ["--experimental-transfer"]
                if policy.get("revision"):
                    command += ["--revision", policy["revision"]]
            elif policy["kind"] == "process":
                command += ["--policy-command", *policy["command"]]
            elif policy["kind"] == "openvla":
                self._ensure_runtime(identity, nid, "openvla")
                command += [
                    "--policy-command",
                    self.python("openvla"),
                    "-m",
                    "robogogogo.workbench.openvla_policy",
                    "--checkpoint",
                    policy["checkpoint"],
                    "--device",
                    policy["device"],
                ]
                if policy.get("revision"):
                    command += ["--revision", policy["revision"]]
            elif policy["kind"] == "lerobot":
                contract_path = policy.get("dataset")
                if policy.get("contract") is not None:
                    contract_path = str(folder / "training-contract.json")
                    Path(contract_path).write_text(json.dumps(policy["contract"], indent=2))
                model_runtime = (
                    "lerobot-cuda" if policy.get("device", "cpu") == "cuda" else "lerobot"
                )
                self._ensure_runtime(identity, nid, model_runtime)
                command += [
                    "--policy-command",
                    self.python(model_runtime),
                    "-m",
                    "robogogogo.workbench.lerobot_policy",
                    "--checkpoint",
                    policy["checkpoint"],
                    "--contract",
                    contract_path,
                    "--device",
                    policy.get("device", "cpu"),
                ]
                if policy.get("expected_local_file_sha256") is not None:
                    expected_path = folder / "expected-checkpoint-files.json"
                    expected_path.write_text(json.dumps(policy["expected_local_file_sha256"]))
                    command += ["--expected-local-files", str(expected_path)]
                if policy.get("revision"):
                    command += ["--revision", policy["revision"]]
            else:
                command += [
                    "--policy",
                    policy.get("factory") if policy["kind"] == "python" else policy["kind"],
                ]
            self._command(
                identity,
                nid,
                command,
                f"Simulating {config.task} · {params['steps']} steps × {len(params['seeds'])} seeds",
            )
            archives = sorted(output.glob("*.zip"))
            for archive in archives:
                Episode(archive)
                self._artifact(identity, nid, archive, archive.name, "episode")
            self._artifact(identity, nid, output / "summary.json", "Run summary", "json")
            return dict(run=output, episodes=archives)
        if kind == "report":
            output = folder / "report.html"
            create_report(inputs["run"], output)
            self._artifact(identity, nid, output, "Open playback", "report")
            return dict(report=output)
        if kind == "dataset":
            if not inputs["episodes"]:
                raise ValueError("No recorded episodes to export")
            self._ensure_runtime(identity, nid, "lerobot")
            output = folder / "dataset"
            command = [
                self.python("lerobot"),
                "-m",
                "robogogogo.workbench",
                "export-lerobot",
                *map(str, inputs["episodes"]),
                "--output",
                str(output),
            ]
            if params.get("videos"):
                command += ["--videos"]
            self._command(identity, nid, command, "Exporting an aligned LeRobot dataset locally")
            self._artifact(identity, nid, output / "robogogogo.json", "Dataset provenance", "json")
            self._artifact(identity, nid, output / "meta/info.json", "Dataset metadata", "json")
            return dict(dataset=output)
        raise ValueError(f"Unknown node {kind}")

    def _run(self, identity, graph, order):
        nodes = {node["id"]: node for node in graph["nodes"]}
        outputs = {}
        with self.lock:
            self.jobs[identity]["status"] = "running"
            self._save(self.jobs[identity])
        active = {
            nid
            for nid in order
            if nodes[nid]["type"] in ("rollout", "report", "dataset", "viewer", "planner")
            or (
                nodes[nid]["type"] == "policy" and nodes[nid]["parameters"].get("kind") == "release"
            )
        }
        for nid in reversed(order):
            if any(edge["source"] == nid and edge["target"] in active for edge in graph["edges"]):
                active.add(nid)
        ancestors = {}
        for nid in order:
            parents = {edge["source"] for edge in graph["edges"] if edge["target"] == nid}
            ancestors[nid] = parents | set().union(*(ancestors[parent] for parent in parents))
        terminals = {
            nid
            for nid in order
            if nodes[nid]["type"] in ("rollout", "report", "dataset", "viewer", "planner")
            or (
                nodes[nid]["type"] == "policy" and nodes[nid]["parameters"].get("kind") == "release"
            )
        }
        targets = {
            nid: {target for target in terminals if nid == target or nid in ancestors[target]}
            for nid in order
        }
        try:
            for nid in order:
                self._check_cancelled(identity)
                if nid not in active:
                    self._update(
                        identity, nid, status="skipped", message="Not connected to an output"
                    )
                    continue
                viable = any(
                    not any(
                        self.jobs[identity]["nodes"][parent]["status"]
                        in ("failed", "blocked", "cancelled")
                        for parent in ancestors[target]
                    )
                    for target in targets[nid]
                )
                if not viable:
                    self._update(
                        identity,
                        nid,
                        status="blocked",
                        message="A required environment or upstream node failed",
                    )
                    continue
                edges = [edge for edge in graph["edges"] if edge["target"] == nid]
                if any(edge["source"] not in outputs for edge in edges):
                    self._update(identity, nid, status="blocked", message="An upstream node failed")
                    continue
                inputs = {
                    edge["target_port"]: outputs[edge["source"]][edge["source_port"]]
                    for edge in edges
                }
                folder = self.root / identity / nid
                folder.mkdir()
                self._update(
                    identity, nid, status="running", message="Running", started_at=time.time()
                )
                try:
                    node = nodes[nid]
                    if node["type"] == "task":
                        connected = [
                            nodes[e["target"]]
                            for e in graph["edges"]
                            if e["source"] == nid and nodes[e["target"]]["type"] == "rollout"
                        ]
                        node = {
                            **node,
                            "preview_seed": connected[0]["parameters"]["seeds"][0]
                            if connected
                            else 0,
                        }
                    outputs[nid] = self._execute(identity, node, inputs, folder)
                    self._update(
                        identity,
                        nid,
                        status="succeeded",
                        message="Complete",
                        finished_at=time.time(),
                    )
                except Cancelled:
                    raise
                except Exception as error:
                    self._update(
                        identity, nid, status="failed", message=str(error), finished_at=time.time()
                    )
            failed = next(
                (
                    (nid, row)
                    for nid, row in self.jobs[identity]["nodes"].items()
                    if row["status"] == "failed"
                ),
                None,
            )
            status, error = (
                ("failed", f"{failed[0]}: {failed[1]['message']}")
                if failed
                else ("succeeded", None)
            )
        except Cancelled:
            status, error = "cancelled", "Cancelled by the user"
        except Exception as exc:
            status, error = "failed", str(exc)
        with self.lock:
            self.jobs[identity].update(status=status, error=error, finished_at=time.time())
            for row in self.jobs[identity]["nodes"].values():
                if row["status"] in ACTIVE:
                    row.update(
                        status="cancelled" if status == "cancelled" else "blocked",
                        message=error or "Not executed",
                    )
            self._save(self.jobs[identity])

    def close(self):
        with self.lock:
            self.closed = True
            ids = [identity for identity, job in self.jobs.items() if job["status"] in ACTIVE]
        for identity in ids:
            self.cancel(identity)
        self.executor.shutdown(wait=True, cancel_futures=False)
        self.lease.close()
