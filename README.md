# RoboGoGoGo

A visual workbench for **running robot policies in native simulation and inspecting
what happened**. Choose an environment, run compatible controls or a checkpoint,
and keep synchronized camera, state, action and outcome recordings.

RoboGoGoGo supplies the execution and evidence layer for research into robot RSI
and general intelligence across tasks, environments and robot bodies. Those are
research goals; a larger simulator catalog does not establish generalization or
self-improvement.

## Start the workbench

Use Python **3.12 or 3.13** on Linux or macOS, or WSL2 on Windows:

```sh
git clone https://github.com/RoboGoGoGo/RoboGoGoGo.git
cd RoboGoGoGo
./robogogogo
```

The checkout launcher prepares its local environment and opens
**http://127.0.0.1:8765/**. The frontend is bundled; Node.js is needed
only for frontend development. If a compatible Python is missing, the launcher
can use an installed `uv` to obtain Python 3.12.

This README describes the current source checkout. The **v0.20.0 release tag
predates the native simulator expansion**; use the checkout for these additions.
Keep the Git revision with experiments that must be reproduced.

The launcher opens **Start**, with one recommended live robot run. Existing
workbench, draft and run links keep their saved configuration.

1. **Start → Run Panda pushing** launches a paired pretrained policy, robot and
   environment. First use prepares an isolated runtime with visible progress.
2. **Simulate** shows the camera, native task outcome and recording playback.
   Run again, choose another task, or open the advanced editor when needed.
3. **Train** guides you through **task → training plan → review**. Start with a
   setup check or a longer experiment; advanced settings are optional. Each run
   opens its own progress, before/after evaluation and saved-checkpoint view.
4. **Runs** brings simulation and training history together. Reopen recordings,
   inspect checkpoints and compare attempts.
5. **Library** holds robots/assets, environments, models, datasets and packages.
   Help and Settings are secondary controls.

[First-run and navigation qualification](docs/validation/onboarding-0.24.json) covers
native execution, saved history, mobile navigation and installed-wheel pages.

For a quick replay without simulator or model setup, open **Start → Watch a recording**. For a learned CPU policy, use **Library → Models → RL Zoo TQC · Panda
Push** or **Panda Pick and place**. Their first run prepares dependencies and
weights. [Pretrained Panda guide](docs/trained-panda.md).

`./robogogogo --no-browser` prints the URL for a remote session. Use `--port 8876`
for another port or `--workspace /path/to/workspace` for another storage root.
For installation problems, open **Settings → Installation and runtime checks**
or run `./robogogogo doctor --self-test`.
[Support and repair](docs/support-policy.md).

![Start with a paired pretrained robot policy](docs/images/start-workflow.png)

Source labels distinguish **Your workspace** (blue), **Bundled example** (amber),
**Published resource** (purple) and **Imported resource** (teal). A replay keeps
its original outcomes; importing a checkpoint does not mean you trained it.
Workspace means this server, including shared experiments. Unknown and mixed
sources remain explicit. Start and Runs show live workflow/training counts and
statuses, refreshed every four seconds. Runs supports source/status filters and
search. **Finished** describes job execution; native task success is shown in the
individual result. Dataset recordings and selections keep source labels and
links back to their runs.

[Source/status and mobile qualification](docs/validation/workspace-clarity-0.26.json).

Training experiments show Chart.js learning curves with real step/update/time axes,
metric and scale controls, native evaluation bars, trial counts/seeds and data
exports. **Run checkpoint in simulation** is prominent near the top and supports
verified stopped checkpoints as well as completed policies. The saved robot and
environment open automatically. [Research views and checkpoint testing](docs/research-interface.md).

![Source labels and live status in saved workspace history](docs/images/workspace-history.png)

## What is supported

The library contains **101 configured manipulation scenes across 9 backend adapters**,
with robosuite, LIBERO, ManiSkill, RoboCasa, Gymnasium, Genesis World,
MetaWorld, Gymnasium-Robotics and MuJoCo Playground.
Native task definitions, controls and runtime versions stay with each backend.
[Setup, native checks and limitations](docs/simulator-backends.md).

The simulator page opens on **90 robot-arm scenes**; category filters expose
dexterous hands and mobile manipulation. Control Suite, locomotion, maze and
drone starters have been removed from the active catalog. All 50 MetaWorld
previews and new recordings use upright native cameras.

**Environment availability and policy availability are separate.** Native I/O
checks do not supply trained task policies. The earlier 112-scene expansion
validation remains a historical record. [Current catalog checks](docs/validation/manipulation-catalog-v2.json)
and [camera checks](docs/validation/robot-catalog-camera-v1.json) are recorded separately.
The optional RaiSim2 adapter remains available for explicit custom configurations;
it has no built-in scene and native execution remains unverified here. macOS/WSL
installation paths have not received
the same native validation.

The [dependency review](docs/dependency-audit.md) identifies open advisories in
older optional ML framework pins. Their replacements need policy/runtime
requalification before a broader release. Current frontend and application
advisory checks are separate from these optional environments.
The learned Panda policies now use a separately qualified **PyTorch 2.13 CPU**
runtime, with the same per-seed outcomes and retained previous environments.
[Runtime qualification](docs/trained-panda.md#qualified-runtime-update).

| Starting point | Policy inputs and scope | Guide |
|---|---|---|
| Panda Lift reference | Exact RoboPolicy training/export/execution pairing | [Reference experiment](docs/reference-experiment.md) |
| Panda Push / Pick and place | Released CPU TQC actors; simulator state and numeric goals | [Pretrained Panda](docs/trained-panda.md) |
| Panda ToolHang | Published Diffusion Policy; full simulator state, task-specific assembly | [Trained ToolHang](docs/trained-toolhang.md) |
| xArm6 Reach | CPU DDPG; simulator state and numeric goal | [Policy/data loop](docs/policy-data-loop.md) |
| OpenVLA, SmolVLA, π0.5 | Declared LIBERO/Panda camera, state and controller bindings; GPU/runtime requirements vary | [Local VLA guide](docs/vla-playground.md) |
| Your checkpoint | Matching robot, observations, actions, processors and installed inference adapter | [Model import and releases](docs/model-releases.md) |

A Goal node records your instruction. Editing it does not change the native
success evaluator or give a state-based policy language understanding. Unknown
success stays unknown; a completed workflow or a high reward is not automatically
a successful task. [Evaluation scope](docs/context-rule-evaluation.md).

## Learn through interaction

Open **Train** to train native manipulation policies
with SAC/HER or TD-MPC2 latent dynamics and planning, without collecting demonstration datasets. Choose the
task and budget, monitor independent native success, stop/resume, then run the exact
exported actor with camera recordings. [Setup, storage and limits](docs/online-learning.md).
PickPlace supports contact/velocity/grasp observations, mass/friction variation and
fresh physical-condition comparisons. [Physics and model-based learning](docs/physics-learning.md).
![Choose a clear practice plan before starting](docs/images/training-plan.png)

This path uses privileged simulator state and native rewards. The full Kinova3
grocery-sorting qualification completed training but solved 0/3 evaluation episodes.

## Clear responsibilities and shared data

| Component | Responsibility |
|---|---|
| **RoboGoGoGo** | Execute declared environments and policies; record, replay, export experience and evaluate fresh attempts |
| **[RoboPolicy](https://github.com/RoboGoGoGo/RoboPolicy)** | Train/adapt policies and models; preserve dataset/checkpoint lineage and export inference releases |
| **Independent SDK** | Versioned schemas, immutable artifact identities, file/dependency verification and format catalog |
| **RoboAgent** | Coordinate improvement experiments and candidate acceptance through the training/execution interfaces |
| **Cloud service** | Durable storage and scheduling using the same contracts; DB/object-store/cache/queue metadata stays outside portable content |

RoboGoGoGo does not implement model optimization. RoboPolicy can train without
installing the simulation application. Shared contracts describe the actual
robot, controller, ordered state/actions, cameras, units and timing; equal action
vector sizes do not establish compatibility.

- **Environment configuration and contract:** versioned environment packages plus
  the adapter's native `EnvironmentSpec`.
- **Recorded experience:** episode ZIPs containing `episode.json`,
  `trajectory.npz` and camera frames, with T actions and T+1 observations.
- **Training data and models:** native LeRobot/robomimic files and checkpoints,
  with provenance and compatibility metadata; inference releases remain distinct
  from resumable training state.
- **Portable composition:** five package kinds—environment, policy, pipeline,
  workflow and settings—with exact dependency identities.

[Shared data standard](docs/data-standard.md) defines ownership and compatibility.
[Formats and storage locations](docs/data-formats.md) gives the files, import
routes and local/cloud boundaries. The same catalog is available in **Help →
Data formats and storage** and `./robogogogo package formats`.

Workspaces hold jobs, recordings, downloaded assets and isolated environments.
They remain local and are excluded from this repository's Git inventory. Source,
schemas, bundled package definitions, preview images and validation records are
tracked. Moving or updating a checkout does not require deleting its workspace.

## Work with an experiment

| Page | Main use |
|---|---|
| **Workbench** | Configure the graph, robot environment and controls; run and inspect |
| **Simulators / Robots & assets** | Select native scenes and inspect their requirements |
| **Models** | Find a declared learned-policy pairing or import a compatible checkpoint |
| **Runs** | Restore jobs, logs and recordings; compare fresh trials and configure evaluation suites |
| **Datasets** | Curate episodes and export aligned LeRobot data |
| **Packages** | Install/export portable components or a complete workflow with dependencies |
| **Examples / Help** | Open a recorded example, starter workflow or guide |
| **Settings** | Inspect runtime health and configure optional planner connections |

Jobs continue while you move between pages. Copied workbench URLs reopen their
selected draft/run in the same workspace. **Packages → Export with dependencies**
creates a verified bundle for another workspace; URLs alone do not carry its data.

Use **Models → Import and check your policy** for a local or Hugging Face
checkpoint. Policies from completed local RoboAgent runs appear in **Models →
Trained locally**. Each policy still needs its declared native binding.
[Local trained-policy guide](docs/trained-policies.md).

## Integration and development

Environment adapters expose the same observation/action and recording boundary.
Policy adapters can use Python factories, a separate model process, LeRobot or
native robomimic runtimes. Simulator and model dependencies stay in separate
environments. New adapters must pass native conformance before being treated as
executable integrations. [Adapter development](docs/adapter-development.md).

```sh
./robogogogo integrations list
./robogogogo package formats
make help
```

For headless execution and manual runtime setup, see the
[platform guide](docs/platform.md), [backend setup](docs/integrations.md) and
[custom environment guide](docs/custom-environments.md).

The UI lives in `studio/`; Python execution/APIs live in
`src/robogogogo/workbench/`; the independent SDK lives in
`packages/robogogogo-sdk/`. Frontend development needs Node.js 22.6+:

```sh
npm ci --prefix studio
npm run dev --prefix studio
# Start the Python API separately; see the development guide.
```

`npm run build --prefix studio` rebuilds the tracked frontend bundle. Run relevant
local Python/frontend checks and `scripts/check_release.py` before distributing
artifacts. [Development and validation](docs/development.md).

## Guides

- [Current focus audit and quality limits](docs/focus-audit.md)
- [Visual workflow editor](docs/visual-workflows.md)
- [Robots, scenes and assets](docs/simulation-library.md)
- [Repeatable evaluations](docs/evaluation-suites.md)
- [Data collection and policy integration](docs/platform.md)
- [RoboPolicy release exchange](docs/robopolicy.md)
- [Portable package standard](docs/package-standard.md)
- [Models, optional planners and comparisons](docs/model-workflows.md)
- [Goals and language conditioning](docs/goal-nodes.md)

## License and contributions

Original source, documentation, screenshots and robot design assets are licensed
under [Apache-2.0](LICENSE). Third-party code, assets and weights retain their own
terms. See [NOTICE](NOTICE), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md),
[CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). Simulation does
not establish physical hardware readiness.

Generated RoboScenario experience can be imported from a verified dataset ZIP in
**Datasets**, inspected with its original cameras and native outcomes, and used
by RoboPolicy. See [the generation → learning → execution handoff](docs/generated-experience.md)
for contracts, workspace locations and current limits.
