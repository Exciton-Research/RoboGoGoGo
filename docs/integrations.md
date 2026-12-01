# Native benchmark integrations

RoboGoGoGo 0.4 connects LIBERO, ManiSkill, RoboCasa, and AllenAI's VLA Evaluation
Harness to the same observation, action, recording, inspection, and LeRobot export
interfaces. Environments preserve their own controller inputs and success checks.
A shared vector shape does not imply interchangeable actions or policies.

## Local installation

Use Python 3.12 on Linux for these integrations. Commands run from the repository
root. Dependencies and assets stay in local environments and `runs/workbench`.
No system packages or GPU drivers are changed.

```sh
PYTHON=python3.12 bash scripts/setup-workbench.sh --backend=libero --cpu --harness --dev
PYTHON=python3.12 bash scripts/setup-workbench.sh --backend=maniskill --harness --dev
PYTHON=python3.12 bash scripts/setup-workbench.sh --backend=robocasa --cpu --harness --dev
```

The interpreters are `runs/workbench/.venv-libero/bin/python`,
`runs/workbench/.venv-maniskill/bin/python`, and
`runs/workbench/.venv-robocasa/bin/python`. `--harness` installs `vla-eval==0.9.0`
in the selected environment. Use separate environments: LIBERO requires
robosuite 1.4, the standalone robosuite backend uses 1.5.2, and RoboCasa requires
newer robosuite source. RoboCasa and robosuite source dependencies are pinned to
specific commits in `pyproject.toml`.

ManiSkill camera capture needs CUDA-enabled PyTorch even when physics uses
`physx_cpu`. The installer selects PyTorch 2.7.1 with CUDA 12.6 on Linux; its
`--cpu` option is suitable only for state-only ManiSkill configurations. A
compatible NVIDIA driver and Vulkan renderer must already be available.

Assets are explicit downloads, separate from package installation:

```sh
runs/workbench/.venv-libero/bin/python -m robogogogo.workbench download-assets libero
runs/workbench/.venv-maniskill/bin/python -m robogogogo.workbench download-assets maniskill \
  --asset xarm6_robotiq
MUJOCO_GL=egl runs/workbench/.venv-robocasa/bin/python -m robogogogo.workbench download-assets robocasa
```

LIBERO downloads `lerobot/libero-assets` at a resolved Hub revision. Its
configuration defaults to `runs/workbench/libero-config`, avoiding upstream's
interactive home-directory setup. Override `LIBERO_CONFIG_PATH` and
`ROBOGOGOGO_LIBERO_ASSETS` before import if needed. Preparation, downloading and
simulation resolve the same asset directory. After relocating a checkout,
missing paths in app-managed LIBERO configuration are repaired from the current
runtime and cached assets; the original YAML is preserved in a
`config.yaml.before-relocation-*` backup. Explicit custom configurations are
preserved. Workbench workers share workspace configuration and reuse an existing
checkout asset cache when available. Empty or incomplete required asset groups
cannot be reported as successfully prepared. ManiSkill assets default to
`runs/workbench/maniskill-assets` (`MS_ASSET_DIR`); missing robot assets produce
an explicit download instruction. RoboCasa's official texture, fixture, and
object packs occupy several GB inside its installed local package. Optional
AI-generated scene textures require `--asset tex_generative`. Asset licenses
remain those of the upstream datasets; package installation does not grant
rights to redistribute their meshes or images.

## LIBERO

```sh
runs/workbench/.venv-libero/bin/python -m robogogogo.workbench catalog libero
MUJOCO_GL=egl runs/workbench/.venv-libero/bin/python -m robogogogo.workbench run \
  --config examples/workbench/libero-spatial.json --seed 0 --seed 1 \
  --max-steps 20 --policy zero --output runs/workbench/libero-example
```

Task identifiers are `suite/index`, with upstream task ordering zero. Catalog
entries include native task language. At reset the actual language replaces the
configuration's instruction in policy requests and archives. The suite's
benchmark robot is Panda; this constraint belongs to LIBERO and does not limit
the rest of the workbench.

By default `seed % number_of_initial_states` selects an official initial state.
Set `kwargs.init_state_index` to choose one explicitly. Reset applies ten native
zero-action settling steps; configure `kwargs.settle_steps` from 0 to 100 to
change it. The recorded clock starts after settling. Suite, task index, selected
initial state, and settling count are stored in `environment.task_metadata`.
This provenance remains separate from the action contract so different initial
states can be exported together.

The adapter uses native OSC bounds, controller configuration and success checks;
policy state contains robot proprioception. Task objects and simulator state
are excluded. RGB is standardized to top-left origin. The five upstream suites
are catalogued; upstream's broken `libero_100` registration is excluded. These
integration runs are not official LIBERO benchmark scores: short horizons,
initial-state selection, and zero actions serve software verification.

## ManiSkill

```sh
runs/workbench/.venv-maniskill/bin/python -m robogogogo.workbench catalog maniskill
runs/workbench/.venv-maniskill/bin/python -m robogogogo.workbench run \
  --config examples/workbench/maniskill-pick-cube.json \
  --config examples/workbench/maniskill-pick-cube-xarm.json \
  --seed 0 --seed 1 --max-steps 20 --policy zero \
  --output runs/workbench/maniskill-example
```

`robots` names native `robot_uids`; `kwargs.control_mode` is required. The adapter
uses one native environment with a continuous vector action space, converts
batch-size-one tensors, and retains native action bounds, controller settings,
part ordering, termination and success labels. This interface does not flatten
arbitrary Dict action spaces or expose native vectorized training environments.

Only the `agent` observation tree becomes policy state. ManiSkill task extras
can contain ground-truth object poses, goal positions and grasp checks, so those
are excluded. Requested cameras select `sensor_data.<name>.rgb`; sensor resolution
and simulation control frequency must match the declared task contract. Physics
and rendering backends can be selected through native kwargs.

## RoboCasa

```sh
MUJOCO_GL=egl runs/workbench/.venv-robocasa/bin/python -m robogogogo.workbench catalog robocasa
MUJOCO_GL=egl runs/workbench/.venv-robocasa/bin/python -m robogogogo.workbench run \
  --config examples/workbench/robocasa-open-cabinet.json --seed 0 --seed 1 \
  --max-steps 20 --policy zero --output runs/workbench/robocasa-example
```

The adapter registers native kitchen tasks and robots, then uses robosuite's
controller/observation contract. The example uses the mobile `PandaOmron` robot;
other native kitchen robots require compatible controller configurations and
assets. Layout/style selections are explicit native kwargs. Task language is
resolved from the sampled episode metadata at reset. Robot proprioception and
requested cameras reach the policy; object ground truth does not.

## AllenAI VLA Evaluation Harness

Install `--harness` in any chosen simulator environment. A native workbench policy
can run through the harness's actual WebSocket model protocol:

```sh
PYTHON=python3.12 bash scripts/setup-workbench.sh --harness
MUJOCO_GL=egl .venv-workbench/bin/robogogogo-workbench harness-run \
  --config examples/workbench/lift-ur5e.json --seed 0 --seed 1 \
  --episodes-per-task 2 --max-steps 20 --policy zero --output runs/workbench/harness-example
```

This runs the upstream orchestrator locally, saves its SQLite/results artifacts,
and records portable archives in `episodes/`. `--policy module:factory` and
`--policy-command ...` expose existing workbench policies or isolated model
processes. Put `--policy-command` last. Task language, state, timestamps and RGB
cross the real WebSocket boundary. Action validation remains exact; inputs are
never clipped. The harness model server buffers chunks when configured to do so;
the benchmark consumes one vector per native step.

For existing harness model servers, use upstream evaluation configuration:

```yaml
render: gpu
output_dir: runs/workbench/external-harness
server:
  url: ws://localhost:8000
benchmarks:
  - benchmark: robogogogo.workbench.harness:WorkbenchBenchmark
    mode: sync
    paced: false
    episodes_per_task: 2
    params:
      config: examples/workbench/libero-spatial.json
      seeds: [0, 1]
      recordings_dir: runs/workbench/external-harness/episodes
```

```sh
runs/workbench/.venv-libero/bin/vla-eval run --no-docker --config your-harness.yaml
```

Use one task configuration per benchmark entry so its state/action contract is
unambiguous. A model must supply that native controller's action semantics; the
bridge does not automatically translate a model's embodiment or action format.
Dimension specifications include contract fingerprints to expose mismatches.
Success labels remain native; unknown success raises an episode error instead
of becoming a failure label. Harness trial `episode_idx` selects deterministic,
disjoint seed lanes. Simulator time comes from observations, not inference
latency. Sync execution is supported; live execution needs a specialized subclass
with an embodiment-specific safe hold action.

## Inspect, export, and reproduce verification

All integrations produce the same portable archives:

```sh
.venv-workbench/bin/robogogogo-workbench inspect runs/workbench/libero-example/task-000-seed-0.zip
.venv-workbench/bin/robogogogo-workbench report runs/workbench/libero-example \
  --output runs/workbench/libero-example/report.html
.venv-lerobot/bin/robogogogo-workbench export-lerobot \
  runs/workbench/libero-example/task-000-seed-0.zip \
  runs/workbench/libero-example/task-000-seed-1.zip \
  --output runs/workbench/libero-dataset
```

Different embodiments/controllers export separately. Source provenance includes
native task metadata, selected seeds, runtime versions, archive hashes and policy
metadata. No data or model weights are uploaded.

Opt-in checks exercise actual simulator resets, repeated-seed state/RGB,
controller bounds, horizon behavior, portable recording/reload, and a complete
harness WebSocket evaluation. Run with the relevant interpreter and downloaded
assets:

```sh
MUJOCO_GL=egl ROBOGOGOGO_TEST_BACKEND=libero \
  runs/workbench/.venv-libero/bin/python -m pytest --noconftest -q tests/test_workbench_integrations.py
ROBOGOGOGO_TEST_BACKEND=maniskill \
  runs/workbench/.venv-maniskill/bin/python -m pytest --noconftest -q tests/test_workbench_integrations.py
MUJOCO_GL=egl ROBOGOGOGO_TEST_BACKEND=robocasa \
  runs/workbench/.venv-robocasa/bin/python -m pytest --noconftest -q tests/test_workbench_integrations.py
MUJOCO_GL=egl ROBOGOGOGO_TEST_HARNESS=1 \
  .venv-workbench/bin/python -m pytest --noconftest -q tests/test_workbench_integrations.py
```

Native release evidence is recorded in [the 0.4 validation manifest](validation/workbench-0.4.json).
Upstream references: [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO),
[ManiSkill](https://github.com/haosulab/ManiSkill),
[RoboCasa](https://github.com/robocasa/robocasa), and
[AllenAI VLA Evaluation Harness](https://github.com/allenai/vla-evaluation-harness).

Workflow runtime checks
-----------------------

Workflow readiness checks run in a separate cancellable worker with log
heartbeats and a 120-second package-metadata budget. The runtime inventory
keeps its short 8-second budget for UI requests. A slow workflow check does
not trigger installation: only a completed check reporting missing, outdated
or changed dependencies can request managed setup. An exhausted metadata
budget identifies the runtime and leaves its environment intact.

Reopenable workbench links
-------------------------

Choosing an environment, policy model, graph node or run updates the workbench
URL. The query identifies `backend`, `task`, `robot`, `model`, `node`, and
`job` when a matching run is selected. A `draft` content hash restores the
exact graph and settings; descriptive query fields are labels for that snapshot.
Back/Forward, reload and another browser connected to the same workspace
restore the selection. Opening a link never starts a simulation or installation.

Immutable draft JSON files live in `<workspace>/drafts/<sha256>.json`. Moving
the workspace together with its `drafts` and `jobs` folders preserves these
links. Links need the same workspace; they do not upload drafts or embed local
checkpoint paths or goal text. The existing workflow export remains portable
to a different workspace. Missing draft/run references show an explicit error
instead of silently reopening an unrelated browser draft.

Repeated asset checks
---------------------

ManiSkill and RoboCasa preparation records successful checks under
`<workspace>/assets/preparation-receipts/`. A later worker reuses that result
when the runtime identity/version and watched asset folders and extraction
receipts match. Changes or missing paths fall back to native preparation. This
avoids importing the whole simulator solely to recheck an unchanged cache;
scene creation and simulation still initialize the actual native environment.

Local platform audit
--------------------

With the workbench running, use its normal job queue to check each shipped
environment and model workflow. Reports are checkpointed after each case and
resume when the command is repeated. Use a separate report for each step budget:

```bash
.venv-workbench/bin/python scripts/audit-workbench.py --skip-models --steps 2 --output runs/platform-audit/native-matrix.json
.venv-workbench/bin/python scripts/audit-workbench.py --models-only --steps 400 --output runs/platform-audit/policy-matrix.json
```

The audit checks native setup, action execution, recordings, frame retrieval,
and blank/corrupted camera frames. It preserves run IDs and image evidence.
Use `--retry-failed` after fixing a failed case. Task outcomes remain separate
from workflow status: scripted motion checks validate integration, and a
single policy episode is not a benchmark success-rate estimate.
