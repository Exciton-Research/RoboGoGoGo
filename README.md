# robogogogo

A visual robotics workbench for **testing policies in physical simulation** and
**collecting synchronized robot data**. See the robot in its native environment, load a VLA locally from Hugging Face,
and connect model, conversion, simulation, playback and dataset nodes. Tasks, robot embodiments, simulator
backends, policy runtimes, and dataset formats have separate interfaces.

## Install and open the workbench

Use Python **3.12 or 3.13** on Linux or macOS (WSL2 on Windows).
Install directly from this repository:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install 'robogogogo @ git+https://github.com/Exciton-Research/RoboGoGoGo.git'
robogo
```

Or, from a checkout, run one command:

```sh
./robogo
```

The checkout launcher creates its own local environment. Both methods open
**http://127.0.0.1:8765/workbench/**. The frontend is bundled: users do not need
Node.js, npm, or a Next.js build. Only frontend development needs Node.js.
An existing compatible Python interpreter is required; the checkout launcher can
also use `uv` to obtain Python 3.12 if `uv` is installed.

Open **Workflows** in the left sidebar and choose **Watch a real pretrained VLA rollout**, click **Run workflow**, then
**Play recording**. The bundled OpenVLA example controls the native LIBERO robot
and reaches its task goal; replay needs no simulator or GPU. The robot scene
stays visible on the right, with settings on the left and the workflow graph
in the center.

Open **Robots & assets** to browse **12 robot types, 30 scenes and 26 asset
groups**: industrial arms, Baxter, Fetch, SO100, WidowX, assembly fixtures, grocery
objects and kitchens. YCB task settings let you select any of **74 graspable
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

**Test a robot policy** covers other robot presets and your own policies.
It starts with a **Motion check**: smooth native controls that make robot
movement visible. This is a scripted simulation check and ignores the goal.
The robot panel always identifies the selected control. **Zero actions** holds
the robot still; it does not load a model. For language following, select your
Python/LeRobot policy, or **Use pretrained OpenVLA** for a LIBERO Spatial scene.
Choose **Pendulum · CPU check** for a live check without a GPU.
Drag nodes, connect matching ports, edit settings, and inspect the outputs.
Workflows export/import as JSON; drafts save in your browser and run history
persists on disk. **Collect a reusable dataset** also exports through LeRobot.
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

`robogo --no-browser` prints the URL for remote/server use; `--port` changes the
port and `--workspace` changes where runs, environments and downloads are stored.
See [the visual workflow guide](docs/visual-workflows.md) for policy integration,
installation details, data locations, and current scope.

![Workflow workbench with shared app navigation](docs/images/workbench-navigation.png)

## Find your way around

| Navigation | What you do |
|---|---|
| **Workbench** | Edit settings on the left, connect the graph in the center, and watch the robot on the right |
| **Robots & assets** | Browse native scenes and objects without leaving your workflow |
| **Runs** | Reopen jobs, logs, recordings and exported outputs |
| **Examples** | Start a recorded rollout, motion check, local VLA or collection workflow; find optional tools |
| **Help** | Follow the first-run guide and understand controller/model requirements |

Jobs continue in the local server while you visit other pages. Returning restores
your selected run and its controls. Draft edits are saved in the browser.
[App navigation guide](docs/app-navigation.md).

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
- **Gymnasium integration:** bounded continuous vector actions with explicit
  state/image selection and action semantics.
- **Local VLA playground:** visible native robot cameras, a Hugging Face/local
  model loader, explicit observation/action conversion, and a tested OpenVLA
  LIBERO Spatial pairing. A recorded successful single trial ships for replay.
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
git clone https://github.com/Exciton-Research/RoboGoGoGo.git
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

## Optional standalone examples

The main application is the general-purpose workflow workbench. These additional
interfaces are available under **Examples** and use separate local services:

| Tool | Launcher | Default address |
|---|---|---|
| Workflow workbench | `robogo` | `http://127.0.0.1:8765/workbench/` |
| Standalone Panda demo | `robogogogo-demo` | `http://127.0.0.1:8766/examples/panda/` |
| RG Mobile Duo prototype Studio | `robogogogo-studio` | `http://127.0.0.1:8767/simulation/` |

Every launcher accepts `--port`. Existing explicit ports and prototype URLs
(`/simulation/`, `/workflow/`, `/hardware/`, `/execution/`) remain supported.
A page explains which optional service to start when its backend is unavailable.
It does not try to run against an unrelated backend.

**Standalone Panda demo:** scripted contact-based grasping, nine textured YCB
objects, local object imports, manual controls, recording and replay. Optional
OWLv2 supplies object detection; the grasping controller is scripted. See the
[demo guide](docs/demo.md) and [simulation video](docs/videos/panda-grasp-place.mp4).

**RG Mobile Duo prototype:** the earlier reference mobile dual-arm design,
JAX simulation, read-only telemetry, and command-lifecycle tests. It is a design
and integration workspace; the physical robot has not been commissioned. See
the [prototype guide](docs/prototype-studio.md) and [optional tool setup](docs/installation.md).

## Guides

- [App navigation and local services](docs/app-navigation.md)
- [Visual workflow editor](docs/visual-workflows.md)
- [Robots, scenes and asset library](docs/simulation-library.md)
- [Goals and policy language](docs/goal-nodes.md)
- [Local VLA models and robot conversion](docs/vla-playground.md)
- [Policy integration and datasets](docs/platform.md)
- [Simulator integrations and native requirements](docs/integrations.md)
- [Optional standalone Panda example](docs/demo.md)
- [Optional prototype Studio](docs/prototype-studio.md)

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
notice and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for Studio's upstream
software and font licenses. Third-party materials retain their own licenses;
vendor product references do not grant rights to vendor trademarks or CAD.

See [CONTRIBUTING.md](CONTRIBUTING.md) for bug reports and pull requests, and
[SECURITY.md](SECURITY.md) for vulnerability reporting. Redistribution must retain
the applicable license texts and notices. Simulation and conceptual design assets
do not certify a physical robot or establish hardware readiness.
