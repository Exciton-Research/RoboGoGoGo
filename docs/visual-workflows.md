# Visual robotics workflows

RoboGoGoGo 0.5 adds a node canvas backed by actual Python execution. Its purpose
is to make simulation, policy testing, inspection, and data collection accessible
from one local application. The UI uses Next.js and React Flow; Python handles
jobs, simulator environments, recording, and exports.

## Install

Use Python 3.12 or 3.13 on Linux or macOS. On Windows, use WSL2; native Windows
process management is not supported by this release. From a clean virtualenv:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install 'robogogogo @ git+https://github.com/Exciton-Research/RoboGoGoGo.git'
robogo
```

A release wheel, when provided, can instead be installed with
`pip install ./robogogogo-0.5.0-py3-none-any.whl`. Both the wheel and source
package include a prebuilt frontend, a recorded sample, and starter workflows.
No Node.js or npm is needed to install or run the editor.

From a checkout, `./robogo` creates `.venv-launcher`, installs the app locally,
and launches it. It selects an available Python 3.12/3.13, or uses installed `uv`
to obtain Python 3.12. Set `PYTHON` to select an interpreter explicitly. This
bootstrap writes only into the repository, without system Python changes.

The application opens `http://127.0.0.1:8765/workbench/`. Options:

```sh
robogo --no-browser --port 8765
robogo --workspace ./my-workspace
robogo --check
```

For a server, keep it bound to localhost and forward the port over SSH, for
example `ssh -L 8765:127.0.0.1:8765 your-server`. Open the local browser URL.
The application exposes local Python policy execution and is not a public
multi-user hosting service.

## First run

1. Choose **Explore a recorded episode**, then **Run workflow**. The sample is
   recorded robosuite UR5e data; this workflow requires no simulator or GPU.
2. Open **Playback** to scrub cameras, robot state, actions, and metadata.
3. Choose **Test a robot policy**. Select the task node to choose a robot/task.
   **Pendulum · CPU check** is a small live check without GPU rendering.
4. Select the policy and rollout nodes to configure controls, steps and seeds.
5. Run. The application installs a missing runtime and downloads required assets
   in the background, then executes the simulator. Progress appears per node;
   detailed installer/simulator output is available in **Run log**.
6. Open the inspector output or download a portable episode archive.

Simulator installation requires internet access and can take several minutes.
LIBERO assets are hundreds of MB; RoboCasa's kitchen and object packs occupy
several GB. ManiSkill RGB capture requires a compatible NVIDIA GPU/driver and
CUDA-enabled PyTorch, even with CPU physics. MuJoCo RGB needs a working native
OpenGL/EGL renderer. The application does not install drivers or system libraries.
See [backend details](integrations.md) for native requirements.

## Nodes and connections

| Node | Inputs | Outputs | Behavior |
|---|---|---|---|
| Simulation task | — | `task` | A preset or custom TaskConfig JSON |
| Robot policy | — | `policy` | Zero/random baseline, Python factory, or LeRobot checkpoint |
| Run simulation | `task`, `policy` | `run`, `episodes` | Fresh seeded runs in the native simulator |
| Recorded sample | — | `run`, `episodes` | Copies the bundled real recording into this run |
| Inspect episode | `run` | `report` | Offline camera/state/action playback |
| Export LeRobot | `episodes` | `dataset` | Official SDK export with aligned current/next observations |

Connections join matching named ports. Every required input needs exactly one
connection. The backend validates the whole graph before creating an execution
job: invalid types, missing inputs, duplicate connections, duplicate IDs, unknown
node types, invalid parameters, and cycles are rejected. The node count is
limited to 64 and workflow uploads to 1 MB.

A workflow can branch from a simulation into both playback and dataset export.
Separate simulation branches can use different task/policy configurations.
Nodes execute in dependency order, with one workflow process pipeline active at
a time to avoid concurrent simulator installation. Up to eight runs may queue.
Failed nodes preserve an error and block dependent nodes; independent branches
can continue. Cancelling stops the job's own process group. Stopping the app
cancels active jobs; unexpected shutdowns appear as interrupted after restart.

## Test your own policy

In **Robot policy**, select **My Python policy** and enter `my_policy:factory`.
Install that module into the selected simulator environment. The factory receives
`factory(environment_spec, seed=seed)` and returns a policy implementing
`act(observation, *, instruction)`. It receives standardized RGB, robot state and
language; actions retain the simulator's native controller contract. See the
[Python policy protocol](platform.md) for details.

For **LeRobot checkpoint**, supply a local checkpoint or supported model ID and
the `robogogogo.json` contract sidecar from its training dataset export. Inference
runs in the separate LeRobot environment with the checkpoint's saved processors.
The model must match the task's robot, cameras and action semantics. Referenced
remote checkpoints may download weights. CPU and CUDA inference use separate managed environments. CUDA setup selects
PyTorch with CUDA 12.6 and requires a compatible existing NVIDIA driver. The
editor does not train policies.

## Save, share, and inspect

The workflow name and graph autosave in the browser. Toolbar buttons export and
import a portable JSON graph. Import validates the graph and does not execute
it; review its task and policy settings before clicking Run. Recent runs retain
the exact graph snapshot used for that execution, node outcomes and artifact
links. Run history survives application restarts.

The workflow schema is `robogogogo-workflow-v1`. Each node has `id`, `type`,
`parameters`, and `position`. Connections specify `source`, `target`,
`source_port`, and `target_port`. Definitions and examples are served by
`GET /api/workbench/catalog`; `POST /api/workbench/validate` validates without
running; `POST /api/workbench/jobs` starts a run.

Installed packages default to `~/.local/share/robogogogo`. Checkout launches use
`runs/visual-workbench`. Under that workspace:

- `jobs/<run-id>/job.json` stores graph and execution state.
- `jobs/<run-id>/run.log` stores subprocess logs.
- `jobs/<run-id>/<node-id>/run/` stores portable simulation episodes and summaries.
- `jobs/<run-id>/<node-id>/report.html` stores playback.
- `jobs/<run-id>/<node-id>/dataset/` stores LeRobot export files.
- `environments/` holds managed runtime environments for installed packages.
- `packages/` retains a locally installed wheel for future runtime setup.

Checkout execution reuses compatible existing backend environments from
`setup-workbench.sh`. Missing or outdated runtimes are installed in the managed
workspace with Python 3.12, using the bundled uv installer. If Python 3.12 is not
available, it is downloaded into that workspace. Source and wheel installations
use this same runtime installer. Simulator, asset, model and dataset data remain local;
the application does not upload runs or publish datasets. Downloaded packages
and model repositories still require their normal network access on first use.

## Development and release

UI changes require Node.js 22.6+ and npm. From a checkout:

```sh
npm ci --prefix studio
npm run build --prefix studio
python3.12 -m build
```

The UI build also creates the deterministic `workflows/ui.zip` resource. Commit
that bundle with UI source changes so fresh Git installs do not require Node.js.
The ZIP includes the existing frontend routes, bundled fonts and third-party
notices. Python wheels include it as package data. Source dependency declarations
remain in `pyproject.toml`; UI dependencies remain in `studio/package-lock.json`.

Tests include graph validation, sample execution without simulator installation,
job cancellation, persistence/recovery and API boundaries. Release verification
also exercises actual native rollouts, browser playback/settings, workflow JSON
export, responsive layout, and an installed wheel.

This first version supplies the six node types above, local execution and JSON
sharing. Custom installed node plugins, remote workers, arbitrary workflow loops,
and training orchestration are not implemented. It is not yet an ecosystem on
the scale of n8n or ComfyUI.

[Release validation](validation/workbench-0.5.json) records the executed checks.
