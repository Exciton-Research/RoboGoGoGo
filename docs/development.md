# Development

Python jobs and APIs live in `src/robogogogo/workbench/`. The Next.js frontend
source lives in `studio/`, with the React Flow editor in `studio/src/workbench/`.
The directory name is retained for source layout; there is one current app.

See [adapter development](adapter-development.md) to register an independent
environment integration, run a native conformance check and inspect its workbench
support level without editing built-in presets.

## Local environment

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
make robogogogo PYTHON=.venv/bin/python ARGS="--no-browser"
```

The checkout launcher manages a separate local runtime. For development directly
against `.venv`, run `.venv/bin/robogogogo --no-browser` instead.
For native integration tests, use the backend-specific environments described in
[integrations.md](integrations.md).

## Frontend

Node.js 22.6+ and npm are required for frontend development:

```sh
npm ci --prefix studio
npm run dev --prefix studio
```

The development frontend uses `http://127.0.0.1:3000` and proxies API requests to
`http://127.0.0.1:8765` by default. Set `ROBOGOGOGO_API_URL` for another backend.
The Python backend must also be running.

```sh
npm test --prefix studio
npm run typecheck --prefix studio
npm run format:check --prefix studio
npm run build --prefix studio
```

The production build replaces the generated static directory and rebuilds the
tracked frontend archive `src/robogogogo/workbench/workflows/ui.zip`. Commit the
archive when changing the frontend. Generated `studio/out/`, `.next/`,
`src/robogogogo/web/` and dependency directories stay ignored.

## Python checks and packaging

```sh
.venv/bin/python -m pytest --noconftest -q tests/test_workbench.py tests/test_visual_workflows.py tests/test_app_navigation.py tests/test_frontend_distribution.py
.venv/bin/ruff check src tests scripts
.venv/bin/python -m build
.venv/bin/python scripts/check_release.py
.venv/bin/python scripts/check_publication.py
```

Native suites require the selected simulator/model environment. The numerical
library tests use the root JAX conftest; workbench-only checks can use
`--noconftest`. Run targeted checks appropriate to a change.

If npm dependencies change, commit the lockfile and regenerate legal notices with
`npm run notices --prefix studio` before the build. Release checks inspect both
the generated frontend, when present, and the bundled UI archive.

Keep run data, checkpoints, caches and credentials local. Existing workbench
recordings and workflows must remain readable across application updates.

## Reliability checks

```sh
python -m robogogogo doctor --self-test --json --workspace runs/installation-check
python -m pytest --noconftest -q tests/test_installation_reliability.py tests/test_managed_setup.py
```

Keep offline checks independent of model downloads and provider credentials. A
managed runtime's incomplete setup marker must survive interruption; its ready
receipt is written only after dependency/import checks. Native tests remain opt-in
and should exercise changed adapters. See [the support policy](support-policy.md).

## Current and retired tests

Run `python -m pytest -q tests` for the current product suite. The retained
engineering tests and fixtures in `tests/retired_tests.json` exercise implementation
removed from this revision, so the existing conftest excludes them from automatic
collection. Their files remain unchanged. Run those historical checks against the
source revision recorded in that manifest. The manifest does not exclude the
current workbench, simulator adapters, package contracts or ColorReach tests.

The original dependency and numerical-test setup is retained. No installed runtime,
dataset, model cache, checkpoint or experiment directory is removed by this cleanup.
