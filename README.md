# RoboGoGoGo

A visual workbench for **reproducible robot policy and simulation experiments**.
Run compatible checkpoints in native simulation, inspect camera/state/action
recordings, compare fresh outcomes and collect synchronized data.

**Choose a simulator:** open **Simulators** for Genesis World, DeepMind Control
Suite, MetaWorld, Gymnasium-Robotics, PyBullet Drones and MuJoCo Playground,
alongside the existing backends. Select a native scene and open its workflow
directly. An optional RaiSim2 adapter connects your licensed SDK.
[Native backends, setup and validation](docs/simulator-backends.md).

Part of the project mission: **robot RSI and general robot intelligence across
tasks, environments and embodiments**. Execution and recording support that research loop; generalization and
learned improvement remain research objectives. [Integration and research priorities](docs/adapter-development.md#next-integration-milestones).

RoboGoGoGo owns execution and inspection; [RoboPolicy](https://github.com/RoboGoGoGo/RoboPolicy)
owns training and inference releases. Start with the
[Panda Lift reference experiment](docs/reference-experiment.md), then use the
supported adapters to connect other declared policy/environment pairings.
Tasks, embodiments, simulators, policy runtimes and data formats have separate
interfaces.

Use **Models → Import and check your policy** for public Hugging Face or local
checkpoints. **Datasets** curates recorded episodes, exports aligned LeRobot data
and prepares fresh comparisons for updated checkpoints. A CPU-only **DDPG · xArm6
Reach** workflow provides a tested second robot pairing with an explicit numeric
goal; it does not interpret language. [Policy and data loop guide](docs/policy-data-loop.md).

A trained **Diffusion Policy · ToolHang** example assembles and hangs the tool with
its pinned Panda environment. It uses full simulator state and does not interpret
language. The Sawyer ToolHang scene still requires your own task policy.
[Run the trained assembly example](docs/trained-toolhang.md).

Two more CPU learned skills are available in **Models**: **RL Zoo TQC · Panda Push**
and **Panda Pick and place**. Each selects its matching native Panda-Gym scene and
records a fresh attempt. These use numeric goals and simulator state.
[Run the pretrained Panda policies](docs/trained-panda.md).

[RoboPolicy](https://github.com/RoboGoGoGo/RoboPolicy) trains native checkpoints
and exports inference releases for this workbench. Panda Lift is the primary
complete reference. The optional ColorReach example learns two known instructions
from RGB and robot state in a small simulated arm environment.
[Learning integration](docs/robopolicy.md).

A Goal override does not redefine a native task's success checker.
[Context, rule following and evaluation scope](docs/context-rule-evaluation.md)
explains current support and the proposed context-learning research path.

Public robomimic datasets and native checkpoints trained outside this workbench
can also be connected through an isolated runtime that preserves their original
robot, controller and observations. [Native robomimic integration](docs/robomimic.md).

Portable model releases can carry checkpoint-bound evidence and a simulation
binding. [Connect releases and assess simulation reliability](docs/model-releases.md).

**Portable packages:** the Packages page installs and exports versioned environment,
policy, pipeline, workflow and settings content. The default examples use that same
format. A small independent SDK defines manifests, file verification and dependency
pins. [Package standard, local commands and migration status](docs/package-standard.md).

**Shared standard:** [Project responsibilities and compatibility](docs/data-standard.md)
separate execution, training and storage while retaining shared artifact identities.

**Bring your own data:** [Formats, storage locations and import routes](docs/data-formats.md)
defines each component and shows how RoboPolicy exports a directly installable ZIP.
The same reference is available in **Help → Data formats and storage** and through
`./robogogogo package formats`. [Runnable format examples](examples/packages/README.md)
cover all five package kinds.

**Share a complete experiment:** Packages → **Export with dependencies** creates
one verified ZIP containing a workflow and its exact environment/policy/pipeline
dependencies. Another workspace installs the complete bundle in one step; failed
validation leaves its library unchanged. CLI: `package export --include-dependencies`.

**Source checkout integrations:** Settings → **Integrations** shows installed environment adapters,
reviewed policy pairings and their exact validation scope. Third-party environment
adapters can run through the same workflow and recorder. Use
`robogogogo integrations list` and `integrations check-environment` to inspect and
exercise them. [Adapter development and current runtime boundaries](docs/adapter-development.md).

For installation problems, open **Settings → Installation and runtime checks** or
run `robogogogo doctor --self-test`. The report separates core installation health,
optional runtime readiness and fresh simulation. [Support boundaries and repair](docs/support-policy.md).

Policies from completed local RoboAgent runs are available in **Models → Trained
locally**. Click **Run simulation** to use the trained weights with their saved
robot and environment. [Local trained-policy guide](docs/trained-policies.md).

## Install and open the workbench

Use Python **3.12 or 3.13** on Linux or macOS (WSL2 on Windows).
Install directly from this repository:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install 'robogogogo @ git+https://github.com/RoboGoGoGo/RoboGoGoGo.git@v0.20.0'
robogogogo
```

Or, from a checkout, run one command:

```sh
./robogogogo
```

The checkout launcher creates its own local environment. Both methods open
**http://127.0.0.1:8765/workbench/**. The frontend is bundled: users do not need
Node.js, npm, or a Next.js build. Only frontend development needs Node.js.
An existing compatible Python interpreter is required; the checkout launcher can
also use `uv` to obtain Python 3.12 if `uv` is installed.

Open **Templates** in the left sidebar and choose **Watch a real pretrained VLA rollout**, click **Run workflow**, then
**Play recording**. The bundled OpenVLA example controls the native LIBERO robot
and reaches its task goal; replay needs no simulator or GPU. The robot scene
stays visible on the right, with settings on the left and the workflow graph
in the center.

Open **Simulators** or **Robots & assets** to browse **151 configured scenes**
and **27 asset groups**. RaiSim2 requires your licensed SDK; the other new backends
prepare isolated runtimes on first use. Each scene and the robot panel has **Choose compatible template**:
select a recommended learned policy where supported, or a motion/data starter
that keeps the chosen environment. The library includes industrial arms, Baxter,
Fetch, SO100, WidowX, assembly fixtures, grocery objects and kitchens. YCB task settings let you select any of **74 graspable
scanned household objects**. Scene-specific assets download when needed.
[Simulation library guide](docs/simulation-library.md).

Choose **Run pretrained OpenVLA locally** to run new inference on your GPU.
**Reset & preview** creates the physical environment without downloading weights.
**Run workflow** installs the isolated simulator/model environments and downloads
the published checkpoint (~15 GB; allow at least 20 GB free VRAM for CUDA).
Select the model node for a compatible Hugging Face or local OpenVLA checkpoint,
and the adapter node for its observation/action conversion. The supplied adapter
supports LIBERO Spatial; other models use a matching Python or LeRobot bridge.
[Robot scene and local VLA guide](docs/vla-playground.md).

**Check robot motion or connect your policy** covers other robot presets and your own policies.
It starts with a **Motion check**: smooth native controls that make robot
movement visible. This is a scripted simulation check and ignores the goal.
The robot panel always identifies the selected control. **Zero actions** sends
native zero commands; it does not load a model. For language following, select a compatible VLA recipe or an explicitly
language-conditioned Python/model-process policy.
Choose **Pendulum · CPU check** for a live check without a GPU.
Drag nodes, connect matching ports, edit settings, and inspect the outputs.
Import your own environment JSON in the task settings and inspect its native
observation/action contract after reset. The original Panda tabletop physics is
one reusable Gymnasium environment with the same recorder, policies and viewer.
[Custom environment and headless workflow guide](docs/custom-environments.md).

Workflows export/import as JSON. The workbench URL tracks the selected task,
model, node and run; copy it to reopen the same graph in this workspace. Saved
graph snapshots and run history persist on disk, with browser autosave as a
local fallback. **Collect a reusable dataset** also exports through LeRobot.
Motion, zero and random controls are pipeline baselines, not task-solving policies.

Every starter workflow includes a **Goal** node with an example instruction.
Type directly in its card or click **Edit goal** in the environment settings
to open its left settings. You can freely try your own goal. Goals are saved
with episodes and exported dataset language. Benchmark feedback is available
in the episode inspector. Recorded demos keep their original instructions;
choose a live workflow to run a new goal. [Goal-node guide](docs/goal-nodes.md).

Running nodes and connections highlight on the canvas. The run panel shows the
current stage, elapsed time and simulation steps, with logs opened automatically.
Native camera frames update during execution; recorded playback is also available
after the run.

`robogogogo --no-browser` prints the URL for remote/server use; `--port` changes the
port and `--workspace` changes where runs, environments and downloads are stored.
See [the visual workflow guide](docs/visual-workflows.md) for policy integration,
installation details, data locations, and current scope.

![Workflow workbench with shared app navigation](docs/images/workbench-navigation.png)

## Find your way around

| Navigation | What you do |
|---|---|
| **Workbench** | Edit settings on the left, connect the graph in the center, and watch the robot on the right |
| **Simulators** | Select a native backend, inspect setup requirements and open a matching scene |
| **Robots & assets** | Browse native scenes and objects without leaving your workflow |
| **Models** | Choose a learned policy recipe and its compatible environment workflow |
| **Runs** | Reopen jobs, logs, recordings and compare fresh attempts |
| **Examples** | Start a recorded rollout, motion check, local VLA or collection workflow; find optional tools |
| **Help** | Follow the first-run guide and understand controller/model requirements |
| **Settings** | Configure local OpenAI/Claude planner connections |

Jobs continue in the local server while you visit other pages. Returning restores
your selected run and its controls. Draft edits are saved in the browser.
[App navigation guide](docs/app-navigation.md).

## Compose model workflows

Open **Models** to choose OpenVLA, SmolVLA or π0.5 with a declared native LIBERO
adapter. Model recipes specify cameras, robot-state representation, checkpoint
revision and action conventions. A compatible Python/LeRobot policy or a local
model process can connect other architectures and robot embodiments.

Add a **Plan robot instructions** node for a manual sequence, OpenAI or
Anthropic/Claude planner. Configure provider keys in **Settings → Connections**;
keys stay outside workflow exports. Camera sharing is an explicit node setting.
The planner generates a budgeted instruction sequence, and the connected policy
performs the control loop. Plan transitions do not assert subtask success.

Use **Runs → Compare policy runs → Configure evaluation** to test selected
policies across environments and seeds with a common 400-step default budget.
Validate every pairing before starting, inspect per-case logs and recordings,
and resume unfinished suites. Custom policies can use saved workflow graphs.
[Evaluation suite guide](docs/evaluation-suites.md).

Use **Runs → Compare policy runs** to compare fresh attempts under declared
task, goal, seed and step-budget conditions. Reports retain errors, unknown
outcomes, latency and provenance. They identify baselines that ignore language
and custom instructions without an independent goal evaluator. Recorded demos
are for replay and are excluded
from fresh-run comparisons.

[Model, planner, custom-process and comparison guide](docs/model-workflows.md).

## Python integrations

The backend-neutral workbench currently provides:

- **robosuite integration:** task and robot catalogs, seeded runs, configurable
  camera views, native controller contracts, and single- or multi-robot scenes.
  Native checks cover UR5e lifting, Sawyer stacking, and a two-arm lifting task.
- **LIBERO:** task-suite catalog, benchmark initial states, native language,
  OSC actions, and multi-camera recording.
- **ManiSkill:** task/robot catalog, explicit control modes, CPU physics with
  GPU RGB capture; native checks cover Panda and xArm6.
- **RoboCasa:** kitchen tasks with mobile manipulation, layout/style selection,
  native task language, and controller metadata.
- **AllenAI VLA Evaluation Harness:** native benchmark and model-server bridges,
  WebSocket evaluation, repeated trials, and portable episode collection.
- **Stable-Baselines3 / SB3 Contrib:** two released TQC actors for Panda pushing
  and pick-and-place, pinned native Panda-Gym/PyBullet execution, CPU inference
  and recorded numeric-goal outcomes.
- **Gymnasium integration:** bounded continuous vector actions with explicit
  state/image selection and action semantics.
- **Local VLA playground:** visible native robot cameras, a Hugging Face/local
  model loader, explicit observation/action conversion, and native OpenVLA,
  SmolVLA and π0.5 recipes. A recorded successful OpenVLA trial ships for replay.
- **Policy integration:** in-process Python factories or an isolated model
  process. A LeRobot checkpoint bridge checks the robot/control contract and
  loads the checkpoint's saved preprocessing and postprocessing.
- **Data collection:** aligned state, actions, multi-camera RGB, rewards,
  terminal flags, task instructions, seeds, and policy provenance. Archives are
  readable and validated without importing the simulator.
- **LeRobot export:** official SDK datasets with current and next observations,
  camera data, task labels, and source hashes. Export stays local.
- **Run inspection:** an offline HTML report with episode selection, camera
  playback, state traces, actions, errors, and controller metadata.

Physics and task definitions come from the selected backend. Each backend runs
in a separate local environment. Catalog registrations describe upstream options;
validated task/robot combinations are listed in the integration guide.
[Architecture, policy protocol, and data workflow](docs/platform.md).

Install the additional backends with `scripts/setup-workbench.sh
--backend=libero`, `--backend=maniskill`, or `--backend=robocasa`; add `--harness`
for AllenAI evaluation. [Backend setup and runnable examples](docs/integrations.md).

## Run the general workbench

Python dependencies are declared in [`pyproject.toml`](pyproject.toml), including
optional dependency groups for each simulator, the harness, and LeRobot. A
`requirements.txt` is not needed: pip installs these groups directly from the
project metadata. The setup script creates a virtual environment and installs
the selected group; you do not need to create or activate an environment first.

From a fresh checkout, with Python 3.12+ already available:

```sh
git clone https://github.com/RoboGoGoGo/RoboGoGoGo.git
cd RoboGoGoGo
PYTHON=python3.12 bash scripts/setup-workbench.sh
```

This creates `.venv-workbench` for robosuite. Run its commands directly:

```sh
.venv-workbench/bin/robogogogo-workbench catalog robosuite
MUJOCO_GL=egl .venv-workbench/bin/robogogogo-workbench run \
  --config examples/workbench/lift-ur5e.json \
  --config examples/workbench/stack-sawyer.json \
  --config examples/workbench/two-arm-lift.json \
  --seed 0 --seed 1 --max-steps 20 \
  --policy motion --output runs/workbench/first-run
.venv-workbench/bin/robogogogo-workbench report runs/workbench/first-run \
  --output runs/workbench/first-run/report.html
```

Open the generated HTML report in a browser. Omit `MUJOCO_GL=egl` on macOS;
it selects headless EGL rendering on Linux. Zero/random policies are integration
baselines, not task-solving models. Each run uses a new output directory.

For a manual installation of the same default simulator environment:

```sh
python3.12 -m venv .venv-workbench
.venv-workbench/bin/python -m pip install -e '.[workbench]'
.venv-workbench/bin/robogogogo-workbench backends
```

Add `--dev` to the setup script for development tools, or `--harness` for AllenAI
evaluation. Other simulator installations use `--backend=libero`,
`--backend=maniskill`, or `--backend=robocasa` and create separate environments
under `runs/workbench/.venv-<backend>`. Their asset downloads and GPU requirements
are documented in the [integration guide](docs/integrations.md). Install each
simulator in its own environment because their dependency versions differ.
The command-line workbench does not require Node.js or the Next.js frontend.

To enable local LeRobot export and checkpoint inference:

```sh
PYTHON=python3.12 bash scripts/setup-workbench.sh --models --cpu
.venv-lerobot/bin/robogogogo-workbench export-lerobot \
  runs/workbench/first-run/task-000-seed-0.zip \
  runs/workbench/first-run/task-000-seed-1.zip \
  --output runs/workbench/ur5e-dataset
```

Simulator and model environments remain separate because their dependency
requirements differ. Dataset exports keep each robot and control contract
separate. The [full workflow](docs/platform.md) explains model integration,
custom backends, inspection, and verification.

## Make commands

From this checkout:

```sh
make robogogogo  # Prepare the local environment and launch the workbench
make setup       # Prepare the local environment without starting a server
make check       # Show installed simulator/model environments
make help        # List commands and options
```

`make run` and `make workbench` are aliases. Set `PORT=8876` to change the port,
or `ARGS="--no-browser"` for a server session. Set `PYTHON=/path/to/python3.12`
to choose an interpreter. The checkout launcher manages its environment locally.

The application is **RoboGoGoGo**; its installed command is `robogogogo`. The earlier
standalone Panda demo and Mobile Duo prototype implementation have been removed.
Panda robot scenes remain available through the general simulator integrations
and the reusable tabletop environment. Historical engineering tests, documentation,
scripts and assets are retained, with retired tests identified separately from the
current product suite.
Existing workbench workspaces, recordings and downloaded model caches are preserved.

## Guides

- [App navigation and local services](docs/app-navigation.md)
- [Visual workflow editor](docs/visual-workflows.md)
- [Robots, scenes and asset library](docs/simulation-library.md)
- [Custom environments and headless workflows](docs/custom-environments.md)
- [Goals and policy language](docs/goal-nodes.md)
- [Repeatable evaluation suites](docs/evaluation-suites.md)
- [Models, planners and comparison](docs/model-workflows.md)
- [Pretrained CPU Panda pushing and pick-and-place](docs/trained-panda.md)
- [Local VLA models and robot conversion](docs/vla-playground.md)
- [Policy integration and datasets](docs/platform.md)
- [Simulator integrations and native requirements](docs/integrations.md)
- [Native simulator backends and RaiSim2 SDK setup](docs/simulator-backends.md)

## Development

The UI source lives in `studio/`. Python jobs and APIs live in
`src/robogogogo/workbench/`. Frontend development needs Node.js; running the
packaged application does not.

```sh
npm ci --prefix studio
npm run dev --prefix studio
# Run the Python API in another terminal.
```

`npm run build --prefix studio` exports all app pages and rebuilds the bundled
Python frontend. Run the relevant Python/frontend checks and
`scripts/check_release.py` before distributing a wheel or source archive.

## License and contributions

The project's original source code, documentation, screenshots, and robot design
assets are licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for the project
notice and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the frontend's upstream
software and font licenses. Third-party materials retain their own licenses;
vendor product references do not grant rights to vendor trademarks or CAD.

See [CONTRIBUTING.md](CONTRIBUTING.md) for bug reports and pull requests, and
[SECURITY.md](SECURITY.md) for vulnerability reporting. Redistribution must retain
the applicable license texts and notices. Simulation and conceptual design assets
do not certify a physical robot or establish hardware readiness.
