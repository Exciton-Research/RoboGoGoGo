"""Local visual workflow service. Simulator code runs in isolated child processes."""

from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from subprocess import TimeoutExpired

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ...app_info import register_app_info
from ..runtime_status import RUNTIME_PROFILES
from .evaluations import EvaluationManager, plan_evaluation
from .graph import NODES, SCHEMA, presets, templates, validate_graph
from .jobs import JobManager
from .models import RECIPES


def create_app(*, workspace, checkout=None, static=None):
    def bundled_generation():
        from robogogogo_sdk.packages import sha256

        from ...packages.builtins import entries
        from .. import runtime_status

        return (("runtime_profiles", sha256(Path(runtime_status.__file__))),) + tuple(
            (manifest["id"], sha256(Path(str(folder)) / "package.json"))
            for folder, manifest in entries()
        )

    loaded_generation = bundled_generation()

    @asynccontextmanager
    async def lifespan(app):
        app.state.jobs = JobManager(workspace, checkout=checkout)
        app.state.evaluations = EvaluationManager(app.state.jobs)
        app.state.online_training = None
        try:
            yield
        finally:
            if app.state.online_training is not None:
                app.state.online_training.close()
            app.state.evaluations.close()
            app.state.jobs.close()

    app = FastAPI(title="RoboGoGoGo workflows", lifespan=lifespan)
    register_app_info(app, "workbench")
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]", "testserver"]
    )

    @app.middleware("http")
    async def local_requests(request, call_next):
        origin, host = request.headers.get("origin"), request.headers.get("host")
        if origin is not None and origin not in (
            f"http://{host}",
            "http://127.0.0.1:3000",
            "http://localhost:3000",
        ):
            return JSONResponse({"detail": "Local requests only"}, status_code=403)
        if request.method == "POST" and request.url.path == "/api/workbench/datasets/import":
            if request.headers.get("content-type", "").split(";", 1)[0] != "application/zip":
                return JSONResponse({"detail": "Send a dataset ZIP"}, status_code=415)
            return await call_next(request)
        if request.method in ("POST", "PUT"):
            if not request.headers.get("content-type", "").startswith("application/json"):
                return JSONResponse({"detail": "Send application/json"}, status_code=415)
            # Bound chunked bodies as well as requests with Content-Length.
            total, chunks = 0, []
            async for chunk in request.stream():
                total += len(chunk)
                if total > 1024 * 1024:
                    return JSONResponse({"detail": "Workflow exceeds 1 MB"}, status_code=413)
                chunks.append(chunk)
            request._body = b"".join(chunks)
        return await call_next(request)

    def manager(request):
        return request.app.state.jobs

    def online_training(request):
        from .online_training import OnlineTrainingManager

        with manager(request).lock:
            if request.app.state.online_training is None:
                request.app.state.online_training = OnlineTrainingManager(
                    Path(workspace).resolve().parent, checkout=checkout
                )
            return request.app.state.online_training

    @app.get("/api/workbench/activity")
    def activity(request: Request):
        from collections import Counter

        from .jobs import ACTIVE as JOB_ACTIVE
        from .online_training import ACTIVE as LEARNING_ACTIVE

        jobs = manager(request)
        learning = online_training(request)
        groups = {}
        for name, owner, values, active in (
            ("workflows", jobs, jobs.jobs, JOB_ACTIVE),
            ("training", learning, learning.values, LEARNING_ACTIVE),
        ):
            with owner.lock:
                statuses = Counter(v["status"] for v in values.values())
                current = []
                for value in values.values():
                    if value["status"] not in active:
                        continue
                    environment = value.get("request", {}).get("environment", {})
                    label = value.get("name") or " · ".join(
                        [*environment.get("robots", []), environment.get("task", "")]
                    ).strip(" ·")
                    current.append(
                        {
                            "id": value["id"],
                            "status": value["status"],
                            "name": label or value["id"][:8],
                        }
                    )
            groups[name] = {
                "total": sum(statuses.values()),
                "statuses": dict(statuses),
                "active": current,
            }
        return groups

    @app.get("/api/workbench/online-training")
    def learning_runs(request: Request):
        return online_training(request).list()

    @app.post("/api/workbench/online-training", status_code=202)
    def start_learning(value: dict, request: Request):
        try:
            return online_training(request).submit(value)
        except (ValueError, KeyError, TypeError, OSError) as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/workbench/online-training/{identity}")
    def learning_run(identity: str, request: Request):
        try:
            return online_training(request).get(identity, evidence=True)
        except KeyError:
            raise HTTPException(404, "Learning run not found") from None

    @app.get("/api/workbench/online-training/{identity}/metrics")
    def learning_metrics(
        identity: str, request: Request, max_points: int = Query(2000, ge=50, le=5000)
    ):
        from .learning_metrics import history

        try:
            return history(online_training(request).metrics_path(identity), max_points)
        except KeyError:
            raise HTTPException(404, "Learning run not found") from None
        except (OSError, ValueError) as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/workbench/online-training/{identity}/metrics/raw")
    def learning_metrics_raw(identity: str, request: Request):
        from .learning_metrics import raw_snapshot

        try:
            chunks, length = raw_snapshot(online_training(request).metrics_path(identity))
        except (KeyError, FileNotFoundError):
            raise HTTPException(404, "Recorded metrics not found") from None
        except (OSError, ValueError) as error:
            raise HTTPException(422, str(error)) from error
        return StreamingResponse(
            chunks,
            media_type="application/x-ndjson",
            headers={
                "Content-Disposition": f'attachment; filename="{identity}-metrics.jsonl"',
                "Content-Length": str(length),
                "Cache-Control": "no-store",
            },
        )

    @app.post("/api/workbench/online-training/{identity}/cancel")
    def cancel_learning(identity: str, request: Request):
        try:
            return online_training(request).cancel(identity)
        except KeyError:
            raise HTTPException(404, "Learning run not found") from None

    @app.post("/api/workbench/online-training/{identity}/resume", status_code=202)
    def resume_learning(identity: str, value: dict, request: Request):
        try:
            return online_training(request).resume(identity, value["steps"])
        except KeyError:
            raise HTTPException(404, "Learning run or checkpoint not found") from None
        except (ValueError, TypeError, OSError) as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/workbench/online-training/{identity}/open")
    def open_learning(identity: str, request: Request):
        try:
            return policy_imports().save(online_training(request).workflow(identity), {})
        except KeyError:
            raise HTTPException(404, "Learning run not found") from None
        except (ValueError, TypeError, OSError) as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/workbench/online-training/{identity}/physics-evaluate", status_code=202)
    def evaluate_physical_changes(identity: str, request: Request):
        try:
            return request.app.state.evaluations.submit(
                online_training(request).physical_evaluation(identity)
            )
        except KeyError:
            raise HTTPException(404, "Learning run not found") from None
        except (ValueError, TypeError, OSError) as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/workbench/formats")
    def format_reference():
        from robogogogo_sdk import data_formats

        return {**data_formats(), "workspace_root": str(Path(workspace).resolve().parent)}

    def package_store():
        from ...packages.store import PackageStore

        return PackageStore(Path(workspace).resolve().parent, include_bundled=True)

    @app.post("/api/workbench/drafts")
    def save_workflow_draft(value: dict):
        from .drafts import save_draft

        try:
            return save_draft(Path(workspace).resolve().parent, value)
        except (ValueError, TypeError) as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/workbench/drafts/{identity}")
    def workflow_draft(identity: str):
        from .drafts import load_draft

        try:
            return load_draft(Path(workspace).resolve().parent, identity)
        except (ValueError, OSError) as error:
            raise HTTPException(404, "Workflow draft not found in this workspace") from error

    @app.get("/api/workbench/packages")
    def installed_packages():
        return package_store().list()

    @app.post("/api/workbench/packages/install")
    def install_package(value: dict):
        try:
            return package_store().install(value["path"], max_gb=value.get("max_gb", 2))
        except (ValueError, OSError, KeyError, TypeError) as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/workbench/packages/{identity}/workflow")
    def package_workflow(identity: str, settings: str | None = None):
        from ...packages.compiler import compile_workflow

        try:
            store = package_store()
            return {
                "graph": compile_workflow(
                    store,
                    store.by_hash(identity),
                    settings=store.by_hash(settings) if settings else None,
                )
            }
        except (ValueError, OSError, KeyError, TypeError) as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/workbench/packages/{identity}/export")
    def export_package(identity: str, include_dependencies: bool = False):
        try:
            store = package_store()
            entry = store.by_hash(identity)
            folder = Path(workspace).resolve().parent / "package-exports"
            folder.mkdir(parents=True, exist_ok=True)
            suffix = "-bundle" if include_dependencies else ""
            output = folder / (identity + suffix + ".zip")
            if not output.exists():
                store.export(identity, output, include_dependencies=include_dependencies)
            with store.source(output, max_gb=100) as checked:
                if include_dependencies:
                    bundle = store.verify_source(checked)
                    if bundle["root"] != {k: entry[k] for k in ("id", "version", "sha256")}:
                        raise ValueError("Exported bundle differs from the selected package")
                    expected = store.lock(entry)["packages"]
                    if bundle["packages"] != expected:
                        raise ValueError("Exported bundle differs from the dependency lock")
                else:
                    store.verify(checked, identity)
            return FileResponse(
                output,
                filename=entry["id"].replace("/", "-") + "-" + entry["version"] + suffix + ".zip",
            )
        except (ValueError, OSError, KeyError, TypeError) as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/workbench/evaluations/validate")
    async def validate_evaluation(request: Request):
        try:
            plan = plan_evaluation(await request.json())
            return dict(valid=True, **plan)
        except (ValueError, TypeError, KeyError) as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/workbench/evaluations")
    def evaluations(request: Request):
        return request.app.state.evaluations.list()

    @app.post("/api/workbench/evaluations")
    async def create_evaluation(request: Request):
        try:
            return request.app.state.evaluations.submit(await request.json())
        except (ValueError, TypeError, KeyError) as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/workbench/evaluations/{identity}")
    def evaluation(identity: str, request: Request):
        try:
            return request.app.state.evaluations.get(identity)
        except KeyError:
            raise HTTPException(404, "Evaluation not found") from None

    @app.post("/api/workbench/evaluations/{identity}/{action}")
    def evaluation_action(identity: str, action: str, request: Request):
        if action not in ("cancel", "resume"):
            raise HTTPException(404, "Unknown evaluation action")
        try:
            return getattr(request.app.state.evaluations, action)(identity)
        except KeyError:
            raise HTTPException(404, "Evaluation not found") from None
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/workbench/simulators")
    def simulators():
        from ..simulator_catalog import simulator_catalog

        return simulator_catalog(Path(workspace).resolve().parent, checkout)

    @app.get("/api/workbench/catalog")
    def catalog():
        # Catalog assembly reads and validates files. Run it in FastAPI's
        # thread pool so it cannot block health checks or job control.
        import json
        from importlib.resources import files

        from ...packages.builtins import model_recipes
        from ...packages.compiler import catalog as package_catalog
        from ..contracts import TaskConfig
        from .models import compatible_policy_recipes

        # A checkout can change under a running process. Never combine newly
        # read workflow files with the model registry imported before the update.
        if bundled_generation() != loaded_generation:
            raise HTTPException(
                503,
                "Workbench content changed while this server was running. Stop the server with Ctrl+C, restart RoboGoGoGo, then reload. Your workspace and recordings are preserved.",
            )
        if model_recipes() != RECIPES:
            raise HTTPException(
                503,
                "Model recipes changed while this workbench was running. "
                "Stop the server with Ctrl+C, restart RoboGoGoGo, then reload this page. "
                "Your workspace and recordings are preserved.",
            )
        package_presets, package_templates = package_catalog(package_store())

        return dict(
            nodes=NODES,
            presets=[
                {
                    **preset,
                    "compatible_policy_recipes": compatible_policy_recipes(
                        TaskConfig.from_dict(preset["config"])
                    ),
                }
                for preset in [*presets(), *package_presets]
            ],
            templates=[*templates(), *package_templates],
            workspace=str(Path(workspace).resolve().parent),
            models=RECIPES,
            runtime_profiles=RUNTIME_PROFILES,
            assets=json.loads(files(__package__).joinpath("scene-assets.json").read_text()),
            ycb_objects=json.loads(files(__package__).joinpath("ycb-objects.json").read_text()),
        )

    @app.post("/api/workbench/recommendations")
    async def environment_templates(request: Request):
        from .recommendations import recommend_templates

        value = await request.json()
        if not isinstance(value, dict) or set(value) - {"parameters", "goal"}:
            raise HTTPException(422, "Select an environment and optional goal")
        try:
            return recommend_templates(value.get("parameters"), goal=value.get("goal"))
        except (ValueError, TypeError, KeyError) as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/workbench/environment-config")
    async def import_environment_config(request: Request):
        from .graph import task_config

        try:
            value = await request.json()
            if not isinstance(value, dict):
                raise ValueError("Import a TaskConfig JSON object")
            return task_config({"config": value.get("config", value)}).to_dict()
        except (ValueError, TypeError, KeyError) as error:
            raise HTTPException(422, f"Invalid environment configuration: {error}") from error

    @app.get("/api/workbench/previews/{preset}")
    def preview_image(preset: str):
        from importlib.resources import files

        from fastapi.responses import Response

        if preset not in {p["id"] for p in presets()}:
            raise HTTPException(404, "Unknown robot/environment")
        path = files(__package__).joinpath("previews", preset + ".jpg")
        if not path.is_file():
            raise HTTPException(
                404, "Preview not available; create the environment to see its native camera"
            )
        return Response(path.read_bytes(), media_type="image/jpeg")

    def connections():
        from .connections import Connections

        return Connections(Path(workspace).resolve().parent / "settings/connections.json")

    @app.get("/api/workbench/connections")
    def provider_connections():
        return connections().public()

    @app.put("/api/workbench/connections/{provider}")
    async def update_connection(provider: str, request: Request):
        try:
            return connections().update(provider, await request.json())
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.delete("/api/workbench/connections/{provider}")
    def delete_connection(provider: str):
        try:
            return connections().remove(provider)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/workbench/comparisons", status_code=201)
    async def compare(request: Request):
        import uuid

        from ..comparison import write_comparison

        value = await request.json()
        identities = value.get("jobs", []) if isinstance(value, dict) else []
        if (
            not isinstance(identities, list)
            or not 2 <= len(identities) <= 8
            or any(not isinstance(identity, str) for identity in identities)
            or len(set(identities)) != len(identities)
        ):
            raise HTTPException(422, "Select 2–8 distinct fresh runs")
        paths, labels = [], []
        try:
            for identity in identities:
                job = manager(request).get(identity)
                if job["status"] in ("queued", "running"):
                    raise ValueError("Wait for each selected run to finish before comparing")
                candidates = [
                    Path(workspace) / identity / n["id"] / "run"
                    for n in job["graph"]["nodes"]
                    if n["type"] == "rollout"
                ]
                completed = [path for path in candidates if (path / "summary.json").is_file()]
                if not completed:
                    raise ValueError(
                        f"Run {identity[:8]} has no saved trial summary; inspect its error log before comparing"
                    )
                for path in completed:
                    paths.append(path)
                    labels.append(job["name"] + " · " + identity[:8])
            identity = uuid.uuid4().hex
            result = write_comparison(
                paths, Path(workspace).resolve().parent / "comparisons" / identity, labels=labels
            )
            return {
                "id": identity,
                "url": f"/api/workbench/comparisons/{identity}/index.html",
                "result": result,
            }
        except (ValueError, KeyError, OSError) as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/workbench/comparisons/{identity}/{filename}")
    def comparison_file(identity: str, filename: str):
        import uuid

        try:
            if uuid.UUID(identity).hex != identity or filename not in (
                "index.html",
                "comparison.json",
            ):
                raise ValueError()
        except ValueError:
            raise HTTPException(404, "Comparison not found") from None
        path = Path(workspace).resolve().parent / "comparisons" / identity / filename
        if not path.is_file():
            raise HTTPException(404, "Comparison not found")
        return FileResponse(path)

    def selections(request):
        from .selections import Selections

        return Selections(manager(request))

    def policy_imports():
        from .policy_imports import PolicyImports

        return PolicyImports(Path(workspace).resolve().parent)

    def trained_policies(request):
        from .trained_policies import TrainedPolicies

        return TrainedPolicies(Path(workspace).resolve().parent, checkout=manager(request).checkout)

    @app.get("/api/workbench/trained-policies")
    def local_trained_policies(request: Request):
        return trained_policies(request).list()

    @app.post("/api/workbench/trained-policies/{identity}/open")
    def open_trained_policy(identity: str, request: Request):
        try:
            result = trained_policies(request).workflow(identity)
            return policy_imports().save(result, {})
        except KeyError as error:
            raise HTTPException(404, str(error)) from error
        except TimeoutExpired as error:
            raise HTTPException(
                422, "Opening the trained policy timed out. Retry when the machine is less busy."
            ) from error
        except (ValueError, OSError, TypeError) as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/workbench/policies/inspect")
    def inspect_policy(value: dict):
        from .policy_imports import inspect_checkpoint

        try:
            return inspect_checkpoint(value)
        except (ValueError, OSError, TypeError, KeyError) as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/workbench/releases/inspect")
    def inspect_model_release(value: dict):
        from .model_releases import inspect_release

        try:
            return inspect_release(value)
        except (ValueError, OSError, TypeError, KeyError) as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/workbench/releases/import")
    def import_model_release(value: dict):
        from .model_releases import build_import

        try:
            result = build_import(Path(workspace).resolve().parent, value)
            expected = value.get("release_sha256")
            if expected and result["release"]["release_sha256"] != expected:
                raise ValueError("Release changed after inspection; inspect it again")
            if result["graph"]:
                validate_graph(result["graph"])
            validate_graph(result["download_graph"])
            return policy_imports().save(result, value)
        except (ValueError, OSError, TypeError, KeyError) as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/workbench/releases")
    def model_releases():
        import json

        from .model_releases import cache_folder

        root = Path(workspace).resolve().parent
        entries = []
        for file in sorted(
            policy_imports().root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True
        ):
            value = json.loads(file.read_text())
            if "release" in value:
                value["downloaded"] = (
                    cache_folder(root, value["release"]) / "release.json"
                ).is_file()
                value["local_path"] = (
                    str(cache_folder(root, value["release"])) if value["downloaded"] else None
                )
                entries.append(value)
        return entries

    @app.post("/api/workbench/policies/import")
    def import_policy(value: dict):
        try:
            return policy_imports().create(value)
        except (ValueError, OSError, TypeError, KeyError) as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/workbench/policies/{identity}")
    def imported_policy(identity: str):
        try:
            return policy_imports().get(identity)
        except KeyError:
            raise HTTPException(404, "Imported policy not found") from None

    @app.get("/api/workbench/policies/{identity}/retest")
    def retest_policy(identity: str, request: Request):
        try:
            value = policy_imports().get(identity)
            return selections(request).retest(value["selection"], value)
        except KeyError:
            raise HTTPException(404, "Policy or dataset selection not found") from None
        except (ValueError, TypeError, OSError) as error:
            raise HTTPException(422, str(error)) from error

    def datasets(request):
        from .datasets import Datasets

        return Datasets(manager(request).root.parent / "datasets")

    @app.get("/api/workbench/datasets")
    def list_datasets(request: Request):
        return datasets(request).list()

    @app.post("/api/workbench/datasets/import", status_code=201)
    async def import_dataset(request: Request):
        import tempfile
        import zipfile

        from starlette.concurrency import run_in_threadpool

        from ..datasets import MAX_BUNDLE_BYTES

        root = datasets(request).root
        with tempfile.NamedTemporaryFile(prefix=".upload-", suffix=".zip", dir=root) as stream:
            total = 0
            async for chunk in request.stream():
                total += len(chunk)
                if total > MAX_BUNDLE_BYTES:
                    raise HTTPException(413, "Dataset ZIP exceeds 2 GB")
                stream.write(chunk)
            stream.flush()
            try:
                return await run_in_threadpool(datasets(request).import_bundle, Path(stream.name))
            except (ValueError, TypeError, KeyError, OSError, zipfile.BadZipFile) as error:
                raise HTTPException(400, str(error)) from error

    @app.get("/api/workbench/datasets/{identity}/report")
    def dataset_report(identity: str, request: Request):
        try:
            return FileResponse(datasets(request).report(identity), media_type="text/html")
        except KeyError as error:
            raise HTTPException(404, "Dataset not found") from error
        except (ValueError, OSError) as error:
            raise HTTPException(400, str(error)) from error

    @app.get("/api/workbench/selections")
    def list_selections(request: Request):
        return selections(request).list()

    @app.post("/api/workbench/selections", status_code=201)
    def create_selection(value: dict, request: Request):
        try:
            return selections(request).create(value)
        except (ValueError, KeyError, TypeError, OSError) as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/workbench/selections/{identity}")
    def get_selection(identity: str, request: Request):
        try:
            return selections(request).get(identity)
        except KeyError:
            raise HTTPException(404, "Dataset selection not found") from None

    @app.post("/api/workbench/selections/{identity}/export", status_code=202)
    def export_selection(identity: str, value: dict, request: Request):
        try:
            graph = selections(request).export_graph(identity, videos=value.get("videos", False))
            return manager(request).submit(graph)
        except KeyError:
            raise HTTPException(404, "Dataset selection not found") from None
        except (ValueError, TypeError, OSError) as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/workbench/system-check")
    def system_check(runtime: str | None = None):
        from ..doctor import collect_report

        try:
            return collect_report(
                Path(workspace).resolve().parent, checkout=checkout, runtime=runtime
            )
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.post("/api/workbench/self-test", status_code=202)
    def self_test(request: Request):
        graph = next(value["graph"] for value in templates() if value["id"] == "vla-demo")
        graph["name"] = "Installation self-test · recorded workflow"
        try:
            return manager(request).submit(graph)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/workbench/integrations")
    def integrations():
        from ..integrations import integration_catalog

        try:
            return integration_catalog()
        except ValueError as error:
            raise HTTPException(422, str(error)) from error

    @app.get("/api/workbench/runtimes")
    def runtimes(request: Request):
        return manager(request).runtimes()

    @app.post("/api/workbench/validate")
    async def validate(request: Request):
        try:
            graph, order = validate_graph(await request.json())
            return dict(valid=True, graph=graph, order=order)
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/workbench/jobs")
    def jobs(request: Request):
        return manager(request).list()

    @app.post("/api/workbench/jobs", status_code=202)
    async def submit(request: Request):
        try:
            return manager(request).submit(
                await request.json(), identity=request.headers.get("Idempotency-Key")
            )
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(422, str(exc)) from exc

    def find(request, identity):
        try:
            return manager(request).get(identity)
        except KeyError as exc:
            raise HTTPException(404, "Run not found") from exc

    @app.get("/api/workbench/jobs/{identity}")
    def job(identity: str, request: Request):
        return find(request, identity)

    @app.post("/api/workbench/jobs/{identity}/cancel")
    def cancel(identity: str, request: Request):
        find(request, identity)
        return manager(request).cancel(identity)

    @app.post("/api/workbench/preview", status_code=202)
    async def preview(request: Request):
        try:
            params = await request.json()
            graph = dict(
                schema=SCHEMA,
                name="Preview robot environment",
                nodes=[
                    dict(id="task", type="task", parameters=params, position=dict(x=0, y=0)),
                    dict(id="viewer", type="viewer", parameters={}, position=dict(x=300, y=0)),
                ],
                edges=[
                    dict(
                        id="scene-preview",
                        source="task",
                        target="viewer",
                        source_port="scene",
                        target_port="scene",
                    )
                ],
            )
            return manager(request).submit(graph)
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @lru_cache(maxsize=4)
    def recording(path):
        from ..episodes import Episode

        return Episode(path)

    def episode_paths(job):
        return [
            item
            for row in job["nodes"].values()
            for item in row["artifacts"]
            if item["kind"] == "episode"
        ]

    @app.get("/api/workbench/jobs/{identity}/recordings")
    def recordings(identity: str, request: Request):
        job = find(request, identity)
        root = manager(request).root / identity
        from ..policies import recorded_instruction

        values = []
        for item in episode_paths(job):
            episode = recording(root / item["path"])
            values.append(
                dict(
                    path=item["path"],
                    label=item["label"],
                    steps=episode.steps,
                    hz=episode.spec.config.control_hz,
                    seed=episode.manifest["seed"],
                    task=episode.spec.config.task,
                    success=episode.summary()["success"],
                    instruction=recorded_instruction(episode),
                )
            )
        return values

    @app.get("/api/workbench/jobs/{identity}/diagnostics")
    def job_diagnostics(identity: str, request: Request, path: str | None = None):
        from ..diagnostics import analyze_episode
        from .evaluations import diagnose_failure

        job = find(request, identity)
        if path is None:
            return dict(
                error=job.get("error"),
                diagnostic=diagnose_failure(
                    job["error"],
                    (manager(request).root / identity / "run.log").read_text(errors="replace")[
                        -32768:
                    ]
                    if (manager(request).root / identity / "run.log").is_file()
                    else "",
                )
                if job.get("error")
                else None,
            )
        if path not in {item["path"] for item in episode_paths(job)}:
            raise HTTPException(404, "Recording not found")
        root = manager(request).root / identity
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            raise HTTPException(404, "Recording not found")
        return analyze_episode(recording(target))

    @app.get("/api/workbench/jobs/{identity}/frame")
    def recorded_frame(identity: str, path: str, index: int, request: Request):
        from ..live import scene_packet

        job = find(request, identity)
        if path not in {item["path"] for item in episode_paths(job)}:
            raise HTTPException(404, "Recording not found")
        root = manager(request).root / identity
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            raise HTTPException(404, "Recording not found")
        episode = recording(target)
        if not 0 <= index <= episode.steps:
            raise HTTPException(422, "Frame is outside the recording")
        previous = index - 1
        packet = scene_packet(
            episode.spec,
            episode.observation(index),
            phase="playback",
            step=index,
            seed=episode.manifest["seed"],
            action=episode.data["action"][previous] if index else None,
            reward=float(episode.data["reward"][previous]) if index else None,
            success=bool(episode.data["success"][previous])
            if index and episode.data["success_known"][previous]
            else None,
            diagnostics=episode.diagnostics[previous] if index and episode.diagnostics else {},
            policy_name=episode.manifest["policy"].get("name")
            if isinstance(episode.manifest["policy"], dict)
            else None,
            policy=episode.manifest["policy"].get("runtime", {})
            if isinstance(episode.manifest["policy"], dict)
            else {},
        )
        packet["max_steps"] = episode.steps
        return dict(available=True, job_status=job["status"], observation=packet)

    @app.get("/api/workbench/jobs/{identity}/scene")
    def scene(identity: str, request: Request):
        job = find(request, identity)
        root = manager(request).root / identity
        paths = [
            p
            for pattern in ("*/scene.json", "*/run/live.json")
            for p in root.glob(pattern)
            if p.resolve().is_relative_to(root) and p.stat().st_size < 8_000_000
        ]
        if not paths:
            return dict(available=False, job_status=job["status"])
        path = max(paths, key=lambda p: p.stat().st_mtime_ns)
        import json

        return dict(
            available=True,
            job_status=job["status"],
            node=path.relative_to(root).parts[0],
            observation=json.loads(path.read_text()),
        )

    @app.get("/api/workbench/jobs/{identity}/log")
    def log(identity: str, request: Request):
        find(request, identity)
        directory = manager(request).root / identity
        paths = [directory / "run.log", *sorted(directory.glob("*/run/*-policy.log"))]
        parts = []
        for path in paths:
            if not path.is_file() or not path.resolve().is_relative_to(directory):
                continue
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size - 32768))
                parts.append(
                    f"{path.relative_to(directory)}\n"
                    + stream.read().decode("utf-8", errors="replace")
                )
        return dict(text="\n\n".join(parts)[-65536:])

    @app.get("/api/workbench/jobs/{identity}/artifacts/{name:path}")
    def artifact(identity: str, name: str, request: Request):
        job = find(request, identity)
        allowed = {item["path"] for row in job["nodes"].values() for item in row["artifacts"]}
        if name not in allowed:
            raise HTTPException(404, "Artifact not found")
        root = manager(request).root / identity
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise HTTPException(404, "Artifact not found")
        return FileResponse(path, filename=None if path.suffix == ".html" else path.name)

    @app.get("/")
    def home(request: Request):
        # Keep historical root links to explicit experiments working.
        if any(
            key in request.query_params
            for key in ("job", "template", "preset", "draft", "policy", "package")
        ):
            return RedirectResponse("/workbench/?" + request.url.query)
        if static and (Path(static) / "index.html").is_file():
            return FileResponse(Path(static) / "index.html")
        return RedirectResponse("/workbench/")

    if static and Path(static).is_dir():
        app.mount("/", StaticFiles(directory=static, html=True), name="frontend")
    else:

        @app.get("/workbench/")
        def missing_ui():
            return JSONResponse(
                {"detail": "Launch ./robogogogo to load the bundled workflow editor."},
                status_code=503,
            )

    return app
