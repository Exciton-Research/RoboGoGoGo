"""Local visual workflow service. Simulator code runs in isolated child processes."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .graph import NODES, presets, templates, validate_graph
from .jobs import JobManager


def create_app(*, workspace, checkout=None, static=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.jobs = JobManager(workspace, checkout=checkout)
        try:
            yield
        finally:
            app.state.jobs.close()

    app = FastAPI(title="RoboGoGoGo workflows", lifespan=lifespan)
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

    @app.get("/api/workbench/catalog")
    async def catalog():
        return dict(
            nodes=NODES,
            presets=presets(),
            templates=templates(),
            workspace=str(Path(workspace).resolve().parent),
        )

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
            return manager(request).submit(await request.json())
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
    def home():
        return RedirectResponse("/workbench/")

    if static and Path(static).is_dir():
        app.mount("/", StaticFiles(directory=static, html=True), name="frontend")
    else:

        @app.get("/workbench/")
        def missing_ui():
            return JSONResponse(
                {"detail": "Launch ./robogo to load the bundled workflow editor."}, status_code=503
            )

    return app
