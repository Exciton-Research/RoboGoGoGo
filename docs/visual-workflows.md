# Visual robotics workflows

robogogogo 0.13 combines a native robot scene with a node canvas backed by actual Python execution. Its purpose
is to make simulation, policy testing, inspection, and data collection accessible
from one local application. The UI uses Next.js and React Flow; Python handles
jobs, simulator environments, recording, and exports.

## Install

Use Python 3.12 or 3.13 on Linux or macOS. On Windows, use WSL2; native Windows
process management is not supported by this release. From a clean virtualenv:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install 'robogogogo @ git+https://github.com/RoboGoGoGo/RoboGoGoGo.git'
robogogogo
```

A release wheel, when provided, can instead be installed with
`pip install ./robogogogo-0.13.0-py3-none-any.whl`. Both the wheel and source
package include a prebuilt frontend, a recorded sample, and starter workflows.
No Node.js or npm is needed to install or run the editor.

From a checkout, `./robogogogo` creates `.venv-launcher`, installs the app locally,
and launches it. It selects an available Python 3.12/3.13, or uses installed `uv`
to obtain Python 3.12. Set `PYTHON` to select an interpreter explicitly. This
bootstrap writes only into the repository, without system Python changes.

The application opens `http://127.0.0.1:8765/workbench/`. Options:

```sh
robogogogo --no-browser --port 8765
robogogogo --workspace ./my-workspace
robogogogo --check
```

For a server, keep it bound to localhost and forward the port over SSH, for
example `ssh -L 8765:127.0.0.1:8765 your-server`. Open the local browser URL.
The application exposes local Python policy execution and is not a public
multi-user hosting service.

## App navigation

Shared navigation provides **Workbench**, **Robots & assets**, **Runs**,
**Examples** and **Help**. The library and run list open within the editor.
Jobs continue while visiting other pages; returning restores the selected run.
Examples opens starter graphs for review without executing them.
[Navigation and service guide](app-navigation.md).

## Models and planners

The model library provides OpenVLA, SmolVLA and π0.5 recipes with explicit
compatibility requirements. Planner nodes support manual instruction sequences,
OpenAI and Anthropic/Claude. Settings stores provider connections locally, outside
workflow JSON. Runs links to matched/descriptive experiment comparison and repeatable
[task/policy/seed evaluation suites](evaluation-suites.md).
[Full model workflow guide](model-workflows.md).

## Workspace layout

The left sidebar holds workflow settings, simulator setup, node parameters,
starter workflows, the node library and recent runs. Select a node in the center
React Flow canvas to open its settings on the left. The right **Robot & environment**
panel keeps the native cameras, task feedback and recording playback visible.
Each side panel scrolls independently. On narrow screens, the panels stack.
[Layout validation](validation/workbench-layout.json).

## First run

1. Open **Templates** in the left sidebar. Choose **Watch a real pretrained VLA rollout**, then **Run workflow** and
   **Play recording** in the robot scene. No GPU or simulator is required.
2. Choose **Run pretrained OpenVLA locally**. **Reset & preview** creates the
   native robot scene without model weights. **Run workflow** downloads and runs
   the compatible model locally. See the [VLA guide](vla-playground.md) for its
   hardware requirements and supported model/robot conversion.
3. Choose **Check robot motion or connect your policy** for other robot/task presets and policies.
   Its default **Motion check** moves native controls with a scripted signal;
   it ignores the goal. **Selected control** identifies this mode and provides
   **Choose policy**. Zero actions sends native zero commands; position-target controllers can move toward zero.
   **Pendulum · CPU check** runs without GPU rendering.
4. Select nodes to configure the model, adapter, controls, steps and seeds.
   New simulations default to **400 steps per episode** across all starters,
   scene presets and environment recommendations. Existing saved budgets remain unchanged.
5. Running nodes and their incoming connections highlight on the canvas. The
   progress panel shows the current stage, elapsed time and actual simulator
   steps. **Run log** opens automatically and follows new output; quiet workers
   emit an activity message every ten seconds. Cameras update during the rollout,
   with a separate status for model loading, live simulation and recorded frames.
6. Replay the completed episode in the scene or open the detailed inspector.
   Download portable recordings or connect the dataset export node.

Simulator installation requires internet access and can take several minutes.
LIBERO assets are hundreds of MB; RoboCasa's kitchen and object packs occupy
several GB. ManiSkill RGB capture requires a compatible NVIDIA GPU/driver and
CUDA-enabled PyTorch, even with CPU physics. MuJoCo RGB needs a working native
OpenGL/EGL renderer. The application does not install drivers or system libraries.
See [backend details](integrations.md) for native requirements.

## Robots and assets

Use **Robots & assets** to browse native scene previews and filter by robot,
simulator or object. The library supplies 36 scenes across 13 robot variants, with
26 asset groups and 74 supported YCB object choices. The task node's **YCB object**
selector preserves the selection in workflow JSON. See the
[simulation library guide](simulation-library.md) for tasks, downloads and
verification.

## Nodes and connections

| Node | Inputs | Outputs | Behavior |
|---|---|---|---|
| Robot & environment | — | `task`, `scene` | Prepare a preset/custom native environment and reset observation |
| Load VLA model | — | `model` | Download a compatible Hugging Face checkpoint or select local weights |
| Goal | — | `goal` | User instruction sent to connected language-conditioned policies |
| Robot action adapter | `model`, `task`, optional `goal` | `policy` | Match observation preprocessing and native robot actions |
| Robot viewer | `scene` | `viewer` | Expose the native reset scene |
| Robot policy | optional `goal` | `policy` | Motion/zero/random baseline, Python factory, or LeRobot checkpoint |
| Run simulation | `task`, `policy` | `run`, `episodes` | Fresh seeded runs in the native simulator |
| Recorded sample | — | `run`, `episodes` | Copies the bundled real recording into this run |
| Inspect episode | `run` | `report` | Offline camera/state/action playback |
| Export LeRobot | `episodes` | `dataset` | Official SDK export with aligned current/next observations |

Connections join matching named ports. Every required input needs exactly one
connection. The optional `goal` input uses native task language when disconnected.
See the [Goal-node guide](goal-nodes.md) for user instructions and success semantics. The backend validates the whole graph before creating an execution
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

## Add an environment or run a graph from the CLI

The task settings accept **Import environment JSON**. **Reset & preview** exposes
the native control contract in the robot panel. The reusable Panda tabletop is
one ordinary Gymnasium environment with the shared viewer and recorder. Exported
graphs also run with `robogogogo-workbench workflow graph.json --server URL` or a
separate headless workspace. See [custom environments](custom-environments.md).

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

The address bar tracks your selection, for example
`/workbench/?draft=<snapshot-id>&node=model&backend=libero&task=libero_spatial%2F0&robot=Panda&model=smolvla-libero`.
The `draft` identifies an immutable graph snapshot saved in this workspace;
readable parameters identify its task, robot, model and selected node. A run
adds `job=<run-id>` while its graph matches the editor. Editing execution settings
removes that run binding. Back/Forward, copied links and reload restore the saved
graph and selection. Opening a link does not start a simulation. The link requires
access to the same server workspace; use exported JSON or packages to move work
between servers.

The workflow schema is `robogogogo-workflow-v1`. Each node has `id`, `type`,
`parameters`, and `position`. Connections specify `source`, `target`,
`source_port`, and `target_port`. Definitions and examples are served by
`GET /api/workbench/catalog`; `POST /api/workbench/validate` validates without
running; `POST /api/workbench/jobs` starts a run.

Installed packages default to `~/.local/share/robogogogo`. Checkout launches use
`runs/visual-workbench`. Under that workspace:

- `drafts/<snapshot-id>.json` stores immutable graph snapshots used by workbench links.
- `jobs/<run-id>/job.json` stores graph and execution state.
- `jobs/<run-id>/run.log` stores subprocess logs.
- `jobs/<run-id>/<node-id>/run/` stores portable simulation episodes and summaries.
- `jobs/<run-id>/<node-id>/report.html` stores playback.
- `jobs/<run-id>/<node-id>/dataset/` stores LeRobot export files.
- `models/` caches model weights and source metadata.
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

This version supplies the ten node types above, local execution and JSON
sharing. Custom installed node plugins, remote workers, arbitrary workflow loops,
and training orchestration are not implemented. It is not yet an ecosystem on
the scale of n8n or ComfyUI.

[Release validation](validation/workbench-0.8.json) records the executed checks.
