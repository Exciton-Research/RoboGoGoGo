# robogogogo

A visual robotics workbench for **testing policies in physical simulation** and
**collecting synchronized robot data**. See the robot in its native environment, load a VLA locally from Hugging Face,
and connect model, conversion, simulation, playback and dataset nodes. Tasks, robot embodiments, simulator
backends, policy runtimes, and dataset formats have separate interfaces.

## Install and open the visual editor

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

![Robot scene beside a local VLA workflow](docs/images/vla-workbench.png)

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
  --policy zero --output runs/workbench/first-run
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

## Interactive Panda example

The browser example provides a **Panda grasp-and-place environment** and a small
**textured object library** of nine YCB scans: household packages, fruit, and a
Rubik’s Cube. Load one object or a cluttered table, choose a named target, and
collect it into its marked cell. The robot grasps through simulated finger
contact, lifts the selected object, and carries it to a marked
destination, releases it, and withdraws. MuJoCo provides rigid-body dynamics;
Three.js renders the official Panda meshes and live overhead/wrist views.
Seeded reset, explicit 20 Hz stepping, manual control, native RGB recording,
and read-only episode replay are available through the browser and Python API.
A policy interface accepts task instructions, camera images, and proprioception
for future VLA integration. Optional **pretrained OWLv2** locates objects from
free-text descriptions and inspection RGB, then estimates pickup from calibrated
depth without catalog references or dimensions. Catalog matching and a
simulator-pose reference remain available for comparison.

**Import your own object without editing code:** open **Objects → Import a
textured object**, upload a self-contained GLB or OBJ/MTL/texture ZIP, set its
size, and preview its texture and convex collision hull. Load it alone or with
eight distractors, then describe it for OWLv2. Imports stay in your local library.
See [formats and pickup limits](docs/demo.md#import-your-own-textured-object).

**Build your own table:** combine up to nine distinct imported and built-in
objects in the scene editor. Drag their footprints, choose the collection target,
apply the scene, and save layouts locally to reopen later. Custom tables support
repeatable shuffling, reset, manual control, OWLv2 collection, and episode replay.

OWLv2 collection checks the named object after lifting and after release using
RGB-D from multiple cameras and gripper feedback. A missed grasp or slipped
object gets one fresh inspection and retry, without resetting the scene. The
browser and recordings show the checks and recovery history.

The controller is scripted. This is a working simulation demonstration, with
no learned-policy or real-robot performance claim. Start with the
[demo guide](docs/demo.md).

[![Watch the Panda collect a lemon: animated simulation preview](docs/videos/panda-grasp-place.gif)](docs/videos/panda-grasp-place.mp4)

**[Watch the full simulation video (MP4)](docs/videos/panda-grasp-place.mp4)** —
normal-speed pickup, lift, carry, release, and withdrawal, with synchronized
overhead and wrist views. [Recording details and regeneration](docs/videos/README.md).

The original browser Studio provides a local workbench for **RG Mobile Duo**:
a wheeled robot concept with a folding torso, two seven-joint arms, head stereo
cameras, and a camera on each wrist. Python/JAX simulates the robot; a
Next.js/Three.js Studio lets you inspect
its mechanism, plan movement, and record aligned visual demonstrations.

Use it to explore the robot's geometry and dynamics, rehearse guarded motions,
collect RGB/depth and joint-state transitions, or develop integrations against
explicit robot and dataset contracts. You can start entirely in simulation;
neither a physical robot nor a GPU is required.

**Studio status:** simulation and dataset validation work today. The reach
baseline is rule-based. Training, learned checkpoint inference, physical command
execution, and real-robot evaluation still require integration. The mechanical
design is illustrative; physical hardware has not been commissioned.

## Install and run

The standard CPU setup targets **Apple Silicon macOS** and **Linux x86_64/ARM64**.
Install Python 3.11+ (3.12 is used in CI), Node.js 22.6+ (an LTS release), npm, and
Git, then:

```sh
git clone https://github.com/Exciton-Research/robogogogo.git
cd robogogogo
bash scripts/setup.sh
.venv/bin/robogogogo-demo
```

Open **[http://127.0.0.1:8765](http://127.0.0.1:8765)** and choose
**Load cluttered table · 8 objects**, select a target, then **Find & collect target**.
Choose **Find objects with** to compare pretrained detection, catalog matching,
and the simulator reference. The basic installation uses catalog matching for scans.
Use **Record episode** before collection to save RGB and physical state. Stop the
server with Ctrl+C.

For pretrained text detection, install its optional dependencies and weights once:

```sh
.venv/bin/pip install -e '.[vlm]'
.venv/bin/robogogogo-demo --setup-vlm
```

Restart the demo, select **Pretrained OWLv2**, and enter a short description such
as **yellow citrus fruit**. **Find in image** shows the detection without motion;
**Find & collect target** detects again before grasping. OWLv2 runs locally with
pinned Google weights (about 620 MB). Physical collection assumes upright objects
in the calibrated pickup area.

Choose **New household object · sugar carton** for a scan outside the original
eight-object set, alongside all eight original objects (nine total). Click
**Shuffle table** to permute object positions using the next seed. Describe it as
**Sugar carton**, then find and collect it. **Collect remaining · record** collects
all remaining default names and saves a separate episode for each object.
This carton is deliberately excluded
from the catalog image matcher; OWLv2 uses its existing pretrained weights and
confidence checks. If the side view is uncertain, it retries the same text on a
front-camera crop of the visible pickup workspace, then uses higher-resolution
object close-ups confirmed from two views when needed. Neither detection nor
pickup reads object poses.

The setup script creates a local `.venv`, installs Python dependencies, builds
Studio from the npm lockfile, and caches the pinned Panda model and nine YCB
scans. Rerun it
with the same options after updating the checkout. It does not install system
packages or change global Python/npm configuration.

See the **[installation guide](docs/installation.md)** for macOS/Linux prerequisites,
manual installation, headless use, upgrades, and troubleshooting. Intel macOS is
outside the standard setup because current JAX CPU wheels target Apple Silicon.

## Your first session

For object loading, target collection, recording/replay, and policy integration,
follow the [Panda workbench guide](docs/demo.md). To use the original
RG Mobile Duo features below, launch `.venv/bin/robogogogo-studio` and open
`/workflow/` or `/simulation/`.

1. Open **Simulation** from the workflow overview. The robot starts paused.
2. Orbit and zoom the 3D view. Choose **Engineering** to inspect the internal
   packaging. The **Robot** panel controls whole-body reaching, postures, wheels,
   and individual arm goals.
3. To collect a demonstration, switch to **Episode** and choose **Start new
   episode**. This resets the robot and creates a fresh recording.
4. Choose **Execute + capture next RGB**. The default zero action records a valid
   observation/action/next-observation transition. Try **Run rule-based reach**
   for a reach demonstration using simulator target positions.
5. Choose **Save & export episode**, return to **Workflow**, and select
   **Validate dataset** in the episode library.

Follow the **[step-by-step Studio guide](docs/getting-started.md)** for motion
controls, camera capture, recording, exports, and the command test console.
Debug movement controls end the current episode; start a new one before recording
again.

![Workflow overview showing the available stages and an aligned episode validation](docs/images/workflow.png)

## What is implemented

- **One versioned robot:** 31 simulation coordinates, two seven-joint arm command
  groups, camera mounts, actuator catalog geometry, and explicit joint ordering.
- **Simulation:** coupled JAX dynamics, swerve steering, tire slip/friction,
  support-margin monitoring, self-collision checks, and bounded arm/torso detour
  planning. Whole-body reaching coordinates the base, torso, and both arms toward
  a shared hand-center target while preserving final hand spacing.
- **Data:** synchronized simulated RGB, optional renderer ground-truth depth,
  language instructions, joint states, and explicit joint-delta actions. Action
  sources remain labeled as manual, rule-based, reference, or policy.
- **Learning inputs:** archive alignment, robot identity/revision, joint ordering,
  camera consistency, and SHA-256 validation. An archive is an input to an external
  trainer; this repository does not train a model.
- **Hardware observations:** read-only ROS 2/SDK telemetry, measured camera
  calibration, acquisition-time joint synchronization, moving-base localization,
  and scene memory.
- **Command lifecycle tests:** opt-in coordinated arm/gripper commands with
  ownership leases, watchdogs, stop, and takeover in a deterministic test backend.
  This backend is independent of both simulation and physical telemetry.

## Data and persistence

One server is one shared workspace, including across browser tabs. The default
storage location is `runs/studio/`, relative to the directory where you launch it.
Choose a stable directory explicitly when needed:

```sh
.venv/bin/robogogogo-studio --projects "$HOME/robogogogo-runs"
```

- **Save experiment** writes a JSON state checkpoint. Loading it pauses the robot
  and starts a new recording; it does not restore a visual episode or motion queue.
- **Export .npz** saves the numerical trajectory and model parameters, without RGB.
- **Save & export episode** writes `episodes/<uuid>.zip` and its library summary.
  ZIPs contain aligned observations/transitions, PNG frames, captured depth, and
  physics parameters. Capture the final observation before validating API-created
  episodes; the browser action button does that automatically.

Back up the project directory separately. Git ignores local recordings and
generated UI assets. Existing archives are never silently relabeled when robot
geometry or its revision changes.

## Headless and development use

For the Python engine without Studio or Node.js:

```sh
bash scripts/setup.sh --headless
.venv/bin/python -m robogogogo --headless --steps 100 --export /tmp/mobile-run.npz
```

For development, install test tools and run the checks:

```sh
bash scripts/setup.sh --dev
.venv/bin/pytest -q
.venv/bin/ruff check src tests examples scripts
.venv/bin/ruff format --check src tests examples scripts
npm test --prefix studio
npm run format:check --prefix studio
npm run typecheck --prefix studio
npm run build --prefix studio
```

See **[development and verification](docs/development.md)** for the two-server
development loop, package ownership, targeted tests, and screenshot regeneration.

## Guides

- [Documentation index](docs/README.md)
- [Panda object library, collection, and policy interface](docs/demo.md)
- [Install on macOS or Linux](docs/installation.md)
- [Studio walkthrough](docs/getting-started.md)
- [Architecture and workflow layers](docs/platform.md)
- [Robot design and planning](docs/mobile-robot-design.md)
- [Command execution test console](docs/command-execution.md)
- [Measured hardware perception and ROS integration](docs/hardware-perception.md)
- [Physics conventions and algorithms](docs/physics.md)
- [Development, tests, and screenshots](docs/development.md)

## Scope and limitations

The general workbench supports robots through environment adapters; catalog
registration alone does not establish a validated task/robot combination. Its
first adapters support continuous vector actions and RGB/state observations.
The older mobile Studio targets RG Mobile Duo. Alternate robot selection,
arbitrary URDF import, fixed-base task routes, and standalone structural lab are
not exposed in that Studio. Historical numerical fixtures remain under `tests/fixtures`.

Planning uses conservative self-collision proxies and support sampling with
runtime guards. It does not avoid external obstacles or model payload planning,
terrain, suspension, roll/pitch impacts, or rollover. Fingers are visual geometry;
the numerical grasp/contact/material regressions are not integrated as physical
grasping on this robot. Tire parameters, inertias, geometry, and limits still need
measurement. Nothing in this workbench certifies hardware readiness.

Physical deployment requires selected actuators, measured limits and calibration,
a commissioned command adapter, physical stop integration, and real evaluation.
ROS and SDK adapters currently remain read-only.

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
