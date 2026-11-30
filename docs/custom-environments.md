# Reuse and add environments

An environment supplies physics, observations, native actions and task feedback.
The shared workbench supplies policies, goals, live viewing, recordings, reports
and dataset export. An environment does not need its own application or viewer.

## Panda tabletop environment

The former Panda simulation is rewritten as one Gymnasium environment,
`robogogogo.environments.panda:RoboGoGoGoPandaPlace-v0`. Select
**Panda · reusable tabletop environment** in **Robots & assets**, then choose
a compatible motion or data workflow. The same Goal, policy and rollout nodes
used by other environments apply here.

This environment contains one Panda, a physical table, an orange cube and a
marked placement target. MuJoCo advances explicitly after each action; there
is no background animation. Reset seeds vary the cube position. Its contract is:

| Channel | Meaning |
|---|---|
| Actions | Seven absolute joint position targets in radians, then total finger opening in metres, from 0 to 0.08 |
| State | 25 robot measurements, eight previous commands and simulation time; 34 fields in total |
| RGB | Native overhead and wrist cameras, each 144 × 240 pixels |
| Control | 20 Hz physics timebase; 400-step default horizon |
| Native success | Cube lifted, placed on the target, released and settled, with the gripper withdrawn |

Object poses remain simulator information and do not enter policy observations.
The shared motion check anchors its absolute commands at the measured reset
pose. It demonstrates movement and recording; it does not solve the task.
LIBERO checkpoints use a different action contract and cannot directly control
this environment. Bring a policy trained for these observations and actions,
or supply an explicit conversion in your policy implementation.

First use downloads the pinned official
[MuJoCo Menagerie Panda model](https://github.com/google-deepmind/mujoco_menagerie/tree/fb36886b3023db08c198264e1e9956ab202c3e3b/franka_emika_panda)
into `<workspace>/assets/panda`. Its source revision, file hashes and upstream
license accompany the local cache; model meshes are not shipped in this package.
An existing asset cache can be selected with `ROBOGOGOGO_PANDA_ASSETS` when using
the direct environment or `run` CLI. Native RGB needs working OpenGL/EGL support.

For a direct native check, after installing the workbench simulator extra:

```sh
robogogogo-workbench run --config examples/workbench/panda-tabletop.json \
  --policy motion --seed 0 --seed 1 --output runs/panda-check
robogogogo-workbench report runs/panda-check --output runs/panda-check/report.html
```

On a headless Linux server, prefix the run with `MUJOCO_GL=egl`. The output is
ordinary portable episodes: inspect them, replay them, compare runs, or pass the
archives to `export-lerobot` in the dataset runtime. A false native success flag
from this motion check is not a failed language-following model trial.

## Import your environment configuration

Select the **Robot & environment** node and click **Import environment JSON**.
Import a TaskConfig JSON, such as
[`panda-tabletop.json`](../examples/workbench/panda-tabletop.json), or a JSON
object containing a `config` field. Import validates configuration without
installing, downloading or running the simulator. An edited Goal is preserved;
an unchanged example goal is replaced by the imported environment instruction.
The advanced JSON editor uses the same validation.

For a custom Gymnasium package, install the package into the selected simulator
runtime. **Environments** shows the interpreter path for installed runtimes:

```sh
/path/shown/in/environments/bin/python -m pip install -e /path/to/my-environment
```

Set `backend` to `gymnasium` and `task` to `my_package:MyRegisteredEnv-v0`.
Gymnasium imports that module to register the environment. Declare:

- `state_keys` for the allowed numeric Dict observation channels.
- `image_keys` to map camera names to native RGB observation keys, or
  `render_camera` for `env.render()` output. Keep TaskConfig `cameras` empty.
- `action_semantics` describing the actual native commands, including units
  and frame. Bounded, one-dimensional continuous Box actions are supported.
- `success_key` for a boolean native `info` field; it defaults to `is_success`.
  Use null when no native outcome is available. Reward is not inferred as success.

These settings live under TaskConfig `kwargs`; other kwargs go to `gym.make`.
The declared control rate must match the environment's native `dt` when present.
Actual reset/step validation checks dimensions, finite values and camera shapes.
Configuration import cannot establish that a custom package is installed or
that a model can solve its tasks.

An environment may expose an optional `env.unwrapped.workbench_spec` dictionary
with `action_names`, `action_semantics`, `observation_names` (per Dict key),
`task_metadata` and `runtime_versions`. Native action semantics are authoritative;
conflicting configured semantics are rejected. For the shared motion check on
absolute joint targets, declare `action_semantics.reference_state`: one list of
state field names per action, whose sum supplies the initial command reference.
See the [Panda implementation](../src/robogogogo/environments/panda/environment.py)
for a complete example. Other policies receive the same EnvironmentSpec.

After **Reset & preview**, expand **Environment contract** in the robot panel.
It shows native action bounds, units, state fields, camera shapes and rate.
**Save environment contract** exports these settings for adapter development.
This is a robot interface description, not a model compatibility certificate.

## Run the same graph without the GUI

Export a workflow with the editor toolbar. Validate it without installation or
execution, or submit it to an existing local workbench:

```sh
robogogogo-workbench workflow my-workflow.json --check
robogogogo-workbench workflow my-workflow.json --server http://127.0.0.1:8765
```

The server path uses its existing runtimes, caches, queue and history, so the
result can be reopened in **Runs**. It prints progress on stderr and the final
job JSON on stdout. Exit status is 0 for a completed workflow, 1 for a failed or
cancelled workflow, and 2 for invalid configuration or submission/setup errors.
Native task failure alone does not mean workflow execution failed.

For a separate headless workspace:

```sh
robogogogo-workbench workflow my-workflow.json --workspace runs/headless
```

This uses the same job engine and can install missing isolated runtimes. Use a
workspace not currently owned by another server; use `--server` to reuse an
already running workbench. Both paths preserve explicit seeds, goals, budgets
and graph parameters. They do not create new benchmark evidence from replaying
bundled demonstrations.

[0.12 integration validation](validation/workbench-0.12.json) records the native,
browser, headless and dataset checks. These checks validate software integration.
