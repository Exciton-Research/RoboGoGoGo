# Native simulator backends

Use the current source checkout; the v0.20.0 release tag predates this expansion.

Open **Simulators** in the main navigation. Select a backend and a native scene,
then **Open … scene**. The link selects its matching task and controls in the
workbench without importing JSON. **Reset & preview** loads native physics and
cameras; **Run motion check** executes bounded controls and records an episode.
Use **Play recording**, seek frames, inspect state/actions or open the report.

![Current manipulation-only simulator library](images/native-simulators.png)

The active catalog contains **101 manipulation scenes across 9 adapters**. The page
starts with **90 robot-arm scenes across eight adapters**; category filters also
show dexterous hands and mobile manipulation. All Control Suite, locomotion,
maze and drone starters have been removed. Their previous
local data and installed environments remain intact.

The following integrations retain native task and controller contracts. Earlier
112-scene conformance results remain a historical expansion record; they include
entries subsequently removed. RaiSim2 remains unverified here because its licensed
SDK and activation are not installed. Motion checks do not supply learned policies.

| Backend | Active scene configurations | Native contract |
|---|---:|---|
| MetaWorld 3.1.2 | 50 | V3 Sawyer tasks, seeded MT1 training-task sampling, XYZ/gripper commands at 80 Hz, native `info.success` |
| Gymnasium-Robotics 1.4.2 | 11 | Four Fetch, three Shadow Hand and four Adroit manipulation tasks |
| Genesis World 1.5.0 | 1 | Panda joint PD targets, native rigid-body contact and offscreen RGB; CPU by default |
| MuJoCo Playground 1.1.0 | 2 | SO101/Trossen cube tasks through native REAF/MuJoCo CPU physics |

Existing robosuite, LIBERO, ManiSkill, RoboCasa and Gymnasium adapters retain their
own task, model and runtime contracts. A simulator being listed does not mean
that its dependencies, assets or policies are already installed on this machine.
The page distinguishes saved managed-setup receipts from first-run setup and
custom adapters' external SDK requirements. It does not launch engines while browsing.

## Runtime and data boundaries

Each new open-source backend has its own managed Python 3.12 environment. Setup
uses the checkout's dependency extra and retains a receipt only after dependency
and import checks pass. Runtime names for these built-in scenes are `genesis`,
`metaworld`, `gym-robotics` and `playground`.

The application, simulator and model processes remain separate. Native runtime
versions, units, coordinate frames, control timing, selected scene and available
success feedback travel with each recorded environment contract. Images are
**480 × 320 RGB**, aligned with state, actions, rewards and terminal flags through
the existing episode format. Models and RoboPolicy datasets still require
matching robot and observation/action contracts. Equal vector sizes do not make
controllers interchangeable.

Defaults retain a 400-step workbench budget. A native task can terminate or time
out sooner. An edited Goal node is recorded as experiment metadata; these native
state/control starters do not interpret language. Task success is recorded only
where an independent native flag is supplied. Playground reward values are
not converted into success labels.

All 50 MetaWorld scenes use the pinned package's **MT1 training-task distribution**.
They do not implement the complete MT10/ML10 held-out benchmark evaluation.
Native goal/object state can be privileged; it is declared in recordings.

MetaWorld defaults to `camera_orientation="upright"`. If the selected native
camera points image-up downward in world coordinates, the adapter rolls that
render camera 180 degrees about its local viewing axis. Native controls, state,
reward and success semantics are preserved. Camera name, applied roll and world-up
projection are recorded. Choose `camera_orientation="native"` to reproduce the
upstream view. All 50 previews were regenerated and reset/step checked; a paired
five-step run produced identical state, reward and success in both modes.
[Camera and catalog validation](validation/robot-catalog-camera-v1.json).


Playground uses **REAF's `cpp` implementation with one world** and automatic reset
disabled. Only native policy observations are exposed; critic observations are
excluded. Its action specs can be unbounded, so this adapter explicitly accepts
an `action_limit` (default ±1) without silently clipping actions. Match that
envelope and the native task's action scaling before connecting a checkpoint.
The tested pins include MuJoCo and MuJoCo Warp **4.0.0**; 4.1.0 changed a field
accessor expected by the pinned REAF release.

Genesis runs native Panda position control and physics, not an image or kinematic
substitute. Its first kernel build can take several minutes; the observed cold
conformance run took about ten minutes including two scene constructions. Native
compiled caches are reused. Linux offscreen imports/rendering use headless
Pyglet/EGL; no desktop window is embedded in the browser. Genesis requires
PyTorch **2.8.0** despite its package metadata omitting that lower bound.

## Advanced custom RaiSim2 adapter

RaiSim2 has no built-in scene or simulator-picker entry. These instructions
apply only to explicitly supplied custom environment configurations.

RaiSim2's engine is proprietary and requires a valid activation key. Its public
bindings/examples have component-specific licenses. This project supplies an
adapter and does not distribute the engine, a key or licensed assets.
[Upstream license](https://github.com/raisimTech/raisim2Lib/blob/main/LICENSE.md)
and [RaiSimPy setup](https://github.com/raisimTech/raisim2Lib/blob/main/raisimPy/README.rst).

Use the SDK's documented CMake build with **RaiSimPy and Rayrai enabled**, targeting
a Python environment containing RoboGoGoGo. Install the bindings into that Python's
site-packages so isolated import checks can resolve them. Then launch with your
local paths:

```sh
export ROBOGOGOGO_RAISIM_PYTHON=/path/to/sdk-python/bin/python
export RAISIM_LOCAL_INSTALL_ROOT=/path/to/raisim2Lib
export RAISIM_ACTIVATION_KEY=/path/to/activation.raisim
./robogogogo --no-browser
```

The default key location is `~/.raisim/activation.raisim`; the third setting is
optional when using it. For an explicit custom configuration, the adapter uses the SDK's
`rsc/anymal/urdf/anymal.urdf`. Its controls are twelve joint torques in Nm, with
zero generalized forces on the floating base and ten physics substeps per control
step. It supplies no standing/locomotion policy. RGB requires the actual Rayrai
renderer; physics-only SDK builds cannot supply camera frames.

Without the SDK/key, workflows stop with an explicit setup message and do not
attempt a nonexistent PyPI installation. Native rendering and dynamics remain
unverified until exercised with a valid local SDK. No placeholder frames or
simulated success are substituted. The active manipulation catalog does not include an ANYmal starter.

## Verification and sources

[The current catalog check](validation/manipulation-catalog-v2.json) verifies that
all 19 locomotion starters are absent from the workbench and simulator pickers.
The records below describe earlier native integration checks; removed scenes
remain only in those historical records.

The [backend validation record](validation/native-simulator-backends-v1.json) and
[maze-navigation checks](validation/native-maze-environments-v1.json) retain
per-scene native checks, runtime versions, camera/archive identities, fresh
workbench jobs, browser checks and the RaiSim setup limitation. Conformance
resets twice at the same seed, steps native controls, validates every recorded
RGB frame and reopens the aligned episode. This establishes integration I/O,
not trained task competence or published benchmark reproduction.

Use the installed runtime's interpreter for native conformance:

```sh
/path/to/runtime/bin/python -m robogogogo integrations check-environment \
  --config /path/to/task-config.json --output /path/to/new-output --steps 4
```

To check whole native catalogs with their existing runtimes, use
`scripts/check-simulator-backends.py --output /path/to/new-output`. Repeat
`--backend` or `--preset` to select a subset; this command installs no packages.

Keep output directories new to preserve earlier evidence. The task configuration
is available in an exported workflow's task node. For whole-workbench execution,
use the Simulators page or the existing evaluation/workflow APIs. Core checks
remain local; no GitHub Actions are needed.

Official implementations:
[Control Suite](https://github.com/google-deepmind/dm_control),
[MetaWorld](https://github.com/Farama-Foundation/Metaworld),
[Gymnasium-Robotics](https://github.com/Farama-Foundation/Gymnasium-Robotics),
[Genesis World](https://github.com/Genesis-Embodied-AI/genesis-world),
[MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground),
and [RaiSim2](https://github.com/raisimTech/raisim2Lib).
Code, assets and learned weights retain their upstream terms. Our data schema
and package metadata do not relicense them.

These backends broaden the environments in which RoboGoGoGo can collect and
inspect experience for the RSI/general-intelligence program. They do not establish
cross-robot policy transfer, a new RoboPolicy training algorithm or recursive
self-improvement.
