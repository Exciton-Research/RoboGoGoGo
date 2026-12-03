# Install robogogogo

Use Python 3.12 or 3.13 on Linux or macOS, or WSL2 on Windows.

## From a checkout

```sh
git clone https://github.com/RoboGoGoGo/RoboGoGoGo.git
cd RoboGoGoGo
make robogogogo
```

`./robogogogo` provides the same launcher when Make is unavailable. It creates
`.venv-launcher` locally and opens `http://127.0.0.1:8765/workbench/`. The frontend
is bundled; Node.js and a frontend build are needed only for development.
Set `PYTHON=/path/to/python3.12` to choose an interpreter. The checkout launcher
can also use an installed `uv` to obtain a compatible Python into its local cache.

`make setup` prepares the environment without starting a server. `make check`
reports installed simulator/model environments. `make help` lists options.

```sh
make robogogogo PORT=8876 ARGS="--no-browser"
```

## Install the Python package

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install 'robogogogo @ git+https://github.com/RoboGoGoGo/RoboGoGoGo.git@v0.20.0'
robogogogo
```

The installed command and `python -m robogogogo` launch the same main workbench.
Use `--port`, `--workspace` or `--no-browser` as needed.

The versioned install above pins the tested application source. To follow
development, install from `main`; native runtime dependency inventories remain
available with each managed setup.

Running the launcher again reuses the existing RoboGoGoGo app when its workspace
matches the requested workspace. It prints the URL, opens the browser unless
`--no-browser` is set, and exits successfully. It does not start a duplicate
server. If a browser helper is unavailable or times out, it quietly prints the
URL for you to open. If the port belongs to another application or a different workspace,
the launcher explains the conflict and leaves that service intact.

## Simulator and model setup

The workbench prepares isolated simulator and model environments when a workflow
needs them. First setup and model downloads can take time; the run panel shows
logs and progress. Model preparation shows checkpoint bytes on disk with an
approximate checkpoint size; runtime and backbone downloads can be additional.
After installation, setup allows up to five minutes to verify critical imports;
CUDA and Transformers libraries can take longer than 30 seconds on a cold start.
If that check times out, the run log identifies the import being checked.
Managed setup keeps its package and Python caches in the workspace, including
when the launching shell has different uv cache settings. Storage quota failures
show an explicit error with the option to choose another `--workspace`.
Reset & preview prepares a simulator without downloading VLA
weights. A recorded OpenVLA example can be replayed without a simulator or GPU.

For explicit backend installation or CLI experiments, see
[simulator integrations](integrations.md) and [the platform guide](platform.md).
Native RGB capture needs the renderer required by the selected backend. CUDA
model inference needs a compatible NVIDIA GPU; macOS supports the CPU workflows.
The xArm6 DDPG workflow uses a managed Python 3.11 environment for the PyBullet
wheel and CPU inference. The launcher can obtain that interpreter locally. This
pairing was verified on Linux; it requires no NVIDIA GPU or external service.
No system driver changes are made by the checkout launcher.

## Update and data locations

Update the checkout, then restart `./robogogogo`. It refreshes its local Python
installation when project metadata changes. From a package installation, repeat
the pip command with `--upgrade`, then restart the app.

Workspaces, model caches and recordings remain local. See
[workspace locations and launcher options](visual-workflows.md).
The earlier standalone examples are no longer part of the application.

## Diagnose and repair

Run `robogogogo doctor --self-test` or open **Settings → Installation and runtime
checks**. Optional runtimes can be absent on a healthy installation. Incomplete
setup is repaired by rerunning the workflow after the active setup stops. Managed
setup verifies dependency compatibility and critical imports before becoming
ready. [Support boundaries and setup receipts](support-policy.md).

A runtime metadata inspection timeout leaves the existing environment intact and
stops the workflow with a retry message. It does not trigger installation: a slow
check is not evidence that packages are missing. Retry after the machine is less
busy. Package version mismatches and incomplete setup still follow their existing
repair paths.

## Launching an existing workbench

Running `./robogogogo` again reuses the server for the same port and workspace.
The launcher checks the catalog with a 30-second budget; a slow filesystem read
must not be mistaken for a broken installation. Catalog assembly runs outside
the HTTP event loop so health requests and job control remain responsive.
A timeout reports that the server is busy and leaves active runs intact. An
HTTP failure includes its status in the launch output.

Built-in package updates use the current built-in catalog definitions. Older
immutable versions stay in the package store for inspection and saved records;
they do not add removed environments back into the default catalog. This also
prevents a retained drone package from breaking startup after drone support was
removed. Existing datasets, environments, job history and recordings are kept.
