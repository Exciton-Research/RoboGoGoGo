# General simulation and data workbench

The target is a general-purpose tool for running robot policies in simulation,
checking their behavior, and collecting reusable data. The implementation keeps
five concepts separate: **task, robot, simulator backend, policy, and dataset**.

The [visual workflow editor](visual-workflows.md) provides a node-based interface
for this pipeline, including managed setup, execution and playback.

## Available integrations

| Component | Current support |
|---|---|
| Physical simulation | robosuite 1.5.2 with MuJoCo 3.3.7; task and robot choices are configuration |
| LIBERO | hf-libero 0.1.5; suite tasks, official initial states, native language and OSC |
| ManiSkill | 3.0.1 / SAPIEN 3.0.3; continuous vector actions, explicit robots/control mode |
| RoboCasa | 1.0.1 at pinned source revision, with pinned robosuite source |
| AllenAI harness | vla-eval 0.9.0; native sync benchmark/model server bridges |
| Other environments | Gymnasium continuous vector Box actions; explicit state/image allowlists |
| Policy runtime | `module:factory` or a separate JSON-lines model process |
| LeRobot | SDK 0.7.0 export and compatible checkpoint inference with saved processors |
| Collection | Multi-camera RGB, robot state, actions, language, rewards, outcomes, seeds |
| Inspection | Offline archive validation and a standalone interactive HTML report |

Native verification covers `Lift` with UR5e, `Stack` with Sawyer, and `TwoArmLift`
with both robots. Other robosuite registrations appear in the catalog but have
not all been tested in this workbench. The generic Gym adapter is checked with
Pendulum as a small transport test, not as a robotics benchmark.
LIBERO, ManiSkill, RoboCasa, and the AllenAI VLA Evaluation Harness have native
adapters. See [installation, protocols, and examples](integrations.md). Existing
frameworks supply physics and tasks; this tool coordinates runs,
policy boundaries, provenance, and datasets. No learned-policy task success or
physical-robot transfer is claimed by the integration checks.

## Install and run

From the repository root, use Python 3.12+:

```sh
PYTHON=python3.12 bash scripts/setup-workbench.sh --dev
.venv-workbench/bin/robogogogo-workbench backends
.venv-workbench/bin/robogogogo-workbench catalog robosuite
MUJOCO_GL=egl .venv-workbench/bin/robogogogo-workbench run \
  --config examples/workbench/lift-ur5e.json \
  --config examples/workbench/stack-sawyer.json \
  --seed 0 --seed 1 --policy random --max-steps 20 \
  --output runs/workbench/my-run
```

`MUJOCO_GL=egl` selects headless rendering on Linux; omit it on macOS. The script
creates a local virtual environment and local caches, without system packages,
driver changes, or model-weight downloads. `PYTHON`, `ROBOGOGOGO_WORKBENCH_VENV`,
and `ROBOGOGOGO_MODEL_VENV` can select the interpreter and environment paths.

Each JSON configuration declares a backend, native task, instruction, robot list,
control rate, horizon, and cameras. Backend-specific options go in `kwargs`.
The native action contract is recorded rather than converted silently between
joint positions, torques, and end-effector deltas. Two-arm and single-arm runs
can therefore have different action and proprioception dimensions.

For Gymnasium Dict observations, `kwargs.state_keys` explicitly lists policy
state inputs and `kwargs.image_keys` maps camera names to observation keys.
`kwargs.render_camera` can name a camera supplied by `env.render()`; set the
native `render_mode` appropriately. `kwargs.action_semantics` is required.
`control_hz` must match the native environment's timestep: the generic adapter
does not change its physics or invent a resampling controller.

Runs create immutable output directories. `protocol.json` freezes the task,
seed, policy, and collection choices. Per-episode JSON and ZIP files remain
inspectable if later trials fail. `summary.json` includes all errors and unknown
outcomes. An aggregate success rate is withheld when any outcome is unknown or
any trial errors; a separately labeled known-outcome rate retains its denominator.
Episode success is the backend criterion on the final recorded transition; an
intermediate success does not replace a later failure. Reward is never treated
as evidence of success. CLI exits are 0 for a completed
suite, 1 for a suite containing trial errors, and 2 for invalid input or setup.

## Bring a policy

A local factory receives the environment specification and seed:

```python
# my_policy.py
class Policy:
    def __init__(self, spec, seed):
        self.spec = spec

    def act(self, observation, *, instruction):
        # observation.state, observation.images, observation.timestamp
        # Return the native action vector described by self.spec.
        return your_model(observation, instruction)


def create_policy(spec, *, seed):
    return Policy(spec, seed)
```

Run with `--policy my_policy:create_policy`. Each episode gets a fresh policy. Simulation stepping is synchronous: physics
does not advance while waiting for inference. This release does not simulate
real-time inference delays or a physical robot command loop.
`close()` is called when provided. The robosuite adapter supplies robot proprioception and selected RGB, excluding
object poses. Gym tasks use their declared native observations or the explicit
state allowlist; those inputs may contain privileged state depending on the task.
Backend `info` dictionaries and success checkers are not supplied to policies;
task outcomes are evaluation metadata. The first
contract supports bounded continuous vectors, state vectors, and HWC uint8 RGB.
Discrete/hybrid actions, depth, tactile arrays, and action-chunk transports need
additional adapters; the architecture does not assume a specific joint count.

To isolate a model's Python, CUDA, or NumPy requirements, use the process bridge:

```sh
MUJOCO_GL=egl .venv-workbench/bin/robogogogo-workbench run \
  --config examples/workbench/two-arm-lift.json --seed 3 --max-steps 20 \
  --output runs/workbench/process-example \
  --policy-command python3 -u examples/workbench/zero_policy.py
```

`--policy-command` must be the last option. It accepts an argument list, not a
shell command. `--policy-timeout` bounds response waiting. Model stdout is JSONL;
diagnostic messages go to stderr, saved in the run's policy log.

The first request has `type: "reset"`, an integer `id`, the full `environment`
specification, and the seed. The model returns the same `id` and `ready: true`
after checking compatibility. An optional `metadata` object in that response
is retained as policy runtime provenance. Each `type: "observation"` request has `id`,
`instruction`, `timestamp`, `state`, and `images`. Images map camera names to
`{"encoding": "png", "data": "<base64>"}`. Return the matching `id` and
`action: [numbers]`. Error responses contain `error`. Stale IDs, malformed
responses, timeouts, nonfinite actions, wrong dimensions, and out-of-bounds
controls stop that trial and are reported. Actions are not silently clipped.

## Inspect and export data

```sh
.venv-workbench/bin/robogogogo-workbench inspect \
  runs/workbench/my-run/task-000-seed-0.zip
.venv-workbench/bin/robogogogo-workbench report runs/workbench/my-run \
  --output runs/workbench/my-run/report.html
```

Open `report.html` locally: choose an episode, scrub or play its camera sequence,
select robot-state channels, inspect actions, and view errors and controller
metadata. Reports embed their data and need no server or internet. By default,
at most 120 camera observations per episode are embedded; the nearest sampled
camera frame is explicitly labeled while the state timeline remains complete.
Use `--camera-samples` to change that limit, up to 1000.
`inspect --frame 10 --images-dir runs/workbench/frame-10` extracts exact recorded
camera frames. This is observation playback, not simulator-state restoration.

Each ZIP contains:

- `episode.json`: schema, backend version, task configuration, robot/control
  contract, camera shapes, seed, policy source, and end reason.
- `trajectory.npz`: T actions/rewards/outcome flags and T+1 state/time observations;
  numeric arrays are loaded with pickle disabled.
- `rgb/<camera-index>/<frame>.png`: T+1 RGB observations for every declared camera.

The offline reader checks dimensions, image shapes, timestamps, action bounds,
terminal transitions, and archive alignment. It does not need the simulator.
Simulator state and hidden task variables are deliberately outside this schema.
Older Panda and mobile-Studio archives remain separate formats.

Install the LeRobot SDK in a different environment:

```sh
PYTHON=python3.12 bash scripts/setup-workbench.sh --models --cpu
.venv-lerobot/bin/robogogogo-workbench export-lerobot \
  runs/workbench/my-run/task-000-seed-0.zip \
  runs/workbench/my-run/task-000-seed-1.zip \
  --output runs/workbench/training-data
```

`--cpu` selects CPU PyTorch on Linux. Omit it when installing the desired GPU
PyTorch build, or manage that environment yourself. The simulator's robosuite
stack and LeRobot currently have incompatible NumPy constraints. Do not install
both extras into one environment. Policy-specific dependencies must be installed
in the model environment as needed.

The exporter uses the official `LeRobotDataset.create`, `add_frame`,
`save_episode`, and `finalize` APIs. It writes a local dataset and does not upload
anything. `--videos` opts into video encoding; embedded images are the default
and do not need a system FFmpeg installation. The SDK chooses an available video
decoder; its PyAV fallback can be used when system FFmpeg libraries are absent.

Each training row contains `observation.state`, `action`, current RGB features,
`next.observation.state`, next RGB features, reward, and separate done,
terminated, truncated, success, and success-known flags. Camera names map to
canonical `camera_0`, `camera_1`, etc. `robogogogo.json` retains original names,
source hashes, seeds, policy provenance, and the full controller contract.
Different robots, controllers, dimensions, camera layouts, or rates require
separate exports; the tool does not hide incompatible semantics by padding data.

## Run a LeRobot checkpoint

Use a checkpoint trained for the exported robot/control contract. Keep its
saved policy preprocessor and postprocessor files beside the weights:

```sh
MUJOCO_GL=egl .venv-workbench/bin/robogogogo-workbench run \
  --config examples/workbench/lift-ur5e.json --seed 7 \
  --output runs/workbench/my-policy --policy-timeout 120 \
  --policy-command .venv-lerobot/bin/python -u \
    -m robogogogo.workbench.lerobot_policy \
    --checkpoint runs/checkpoints/my-policy \
    --contract runs/workbench/training-data/robogogogo.json --device cpu
```

The bridge checks robot identity, native action semantics and bounds, sensor
layout, rate, input features, and output dimensions before motion. It uses the
checkpoint's processors for normalization and action decoding. A checkpoint with
the right vector length but different control semantics is rejected. This is
not an automatic retargeting layer for arbitrary pretrained VLAs. The actual
LeRobot ACT save/load/processor/process path is tested using locally initialized
weights; those integration checks make no policy-competence claim.

## Add an environment backend

An adapter implements `reset(seed) -> Observation`, `step(action) -> StepResult`,
`close()`, and an `EnvironmentSpec` populated at reset. Keep native action meaning
and robot identity explicit. Keep privileged success labels out of observations.
Register a plugin with your package metadata:

```toml
[project.entry-points."robogogogo.environments"]
my_backend = "my_package.adapter:Environment"
```

The entry point is a class or callable accepting `TaskConfig`. Built-ins are
loaded lazily, and third-party plugins cannot shadow built-in backend names.
`robogogogo.workbench` imports without JAX, MuJoCo, robosuite, Gymnasium, or Torch.

## Verification

```sh
ROBOGOGOGO_TEST_ROBOSUITE=1 MUJOCO_GL=egl \
  .venv-workbench/bin/python -m pytest --noconftest -q \
  tests/test_workbench.py tests/test_workbench_native.py
ROBOGOGOGO_TEST_LEROBOT=1 \
  .venv-lerobot/bin/python -m pytest --noconftest -q \
  tests/test_workbench.py tests/test_workbench_native.py
```

Use `--basetemp runs/workbench/test-temp` if the machine's temporary filesystem
has a small quota. Distinct invocations need distinct temporary directories when
running in parallel. The older test suite's root conftest initializes JAX;
`--noconftest` keeps the workbench's minimal integration checks independent.

[The initial 0.3 release verification](validation/workbench-0.3.json) records 30 distinct
workbench cases passing across the simulator and model environments, native
multi-robot collection, official SDK roundtrips, checkpoint-process checks,
browser inspection, packaging, and installer verification. The additional broad
legacy run was interrupted after 403 seconds. Its two observed JAX namespace
failures were fixed and the affected cases passed with JAX 0.7.1 and 0.12.1;
a complete legacy-suite pass is not claimed.

## Supporting libraries

The repository also retains numerical physics, planning, perception, robot
contracts, read-only hardware integration, and command-runtime libraries.
These are reusable Python components. The retired Panda and Mobile Duo apps,
their HTTP APIs and browser pages are no longer shipped. The main application
uses native simulator backends and the workflow API described above.
