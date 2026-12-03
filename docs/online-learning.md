# Train through interaction

Open **Train** to train native robosuite or
Gymnasium-Robotics manipulation policies without demonstration datasets. A scene
in **Simulators** links directly to its training selection. RoboGoGoGo owns native
physics, resets, reward/success semantics and recording; RoboPolicy owns SAC/HER or TD-MPC2,
replay, optimizers and resumable checkpoints. The SDK owns the shared requests and
portable state/action binding.

Choose a task, interaction budget, worker count and evaluation episodes. The first
run prepares an isolated CPU runtime. Keep setup logs open to see progress.
Training runs without per-step camera encoding. The panel persists across browser
reloads, displays interaction counts, native evaluation outcomes and recent critic
loss, and supports stop/resume. Resume creates a new run with a larger total step
target while preserving its parent. Evaluation uses separate native environments
and seeds outside the training seed range.

Completed runs export the exact actor and its independent evaluation. Use
**Open in workbench** to inspect the graph or **Run simulation** to record the
trained policy in its bound native scene. Playback and camera recordings use the
existing workbench. Native success can remain zero after training; judge the
reported outcomes, not a completed status or a declining loss.

## Stored files

`W` is the server workspace shown in Help:

| Location | Contents |
|---|---|
| `W/learning/<id>/request.json` | Validated native task and SAC/HER settings |
| `W/learning/<id>/status.json`, `run.log` | Managed job lifecycle and setup/worker log |
| `W/learning/<id>/work/` | RoboPolicy run, metrics, evaluations and source provenance |
| `W/learning/<id>/work/checkpoints/` | Inventoried resumable learner state, replay and optimizers |
| `W/models/local/online-<id>/0.1.0/` | Portable inference release, actor and checkpoint-bound evidence |
| `W/environments/online-rl-sac292-torch213-physics1/` | Isolated native training/inference runtime |

Browser-managed runs are automatically discovered in Models. Standalone CLI runs
can export a normal model release or package for import. Inference releases omit
replay and optimizer state; copying a checkpoint into the model store does not
register it. The consumer executes the safetensors actor without importing
RoboPolicy. Keep native runtime and robot/controller bindings compatible.

## Current boundaries

The qualified profile is Linux/Python 3.12/CPU SAC, Torch 2.13.0,
Stable-Baselines3 2.9.2, robosuite 1.5.2, Gymnasium 1.4.0,
Gymnasium-Robotics 1.4.2, MuJoCo 3.3.7 and NumPy 1.26.4. Other simulator adapters
retain execution/recording support; they are not automatically training backends.
Existing environments, recordings and datasets remain intact.

Policies use privileged simulator state and numeric goals. RGB recordings are for
inspection, not policy input. Native rewards supply supervision; this is not
unsupervised learning. HER relabels achieved goals using native reward functions.
Resumed workers start new episodes while replay, optimizer, normalization and
learner RNG are restored. The service executes one learning job at a time with up
to four queued/running jobs; the selected worker count controls physics processes.
Machine resource requirements depend on the task and replay capacity.

The 100000-transition Kinova3 grocery run achieved **0/3** native successes and
its mean return decreased. Task availability and a working learner do not imply
competence across all scenes. RSI and cross-robot adaptation remain future work.
See the [RoboPolicy guide](https://github.com/RoboGoGoGo/RoboPolicy/blob/main/docs/online-learning.md)
for CLI training, resume, checkpoints and exact evidence limits.

## Local qualification

Run Python tests with `.venv-workbench/bin/python -m pytest -q`. The explicit
`npm run test:online-training --prefix studio` browser check requires
`ROBOGOGOGO_GUI_BASE_URL` pointing to a disposable workbench and a Playwright
browser. It performs real Kinova3 training, stop/resume, release opening, native
simulation and recording playback; it is not part of the fast frontend tests.
Use `ROBOGOGOGO_TEST_ONLINE_RUN_ID` to reuse an existing completed test run.
[Qualification record](validation/online-learning-0.22.json).

## Physical feedback and world-model learning

RoboGoGoGo 0.23 adds TD-MPC2 selection, PickPlace physical observations and
mass/friction variation, aligned recording feedback and fresh physical-condition
evaluation. [Settings, data contracts, runtime and limits](physics-learning.md).

The `test:physics` script exercises real TD-MPC2 training, export, native recording
and all nine physical-condition trials. It accepts `ROBOGOGOGO_TEST_PHYSICS_RUN_ID`,
`ROBOGOGOGO_TEST_PHYSICS_JOB_ID` and `ROBOGOGOGO_TEST_PHYSICS_EVALUATION_ID` to
reinspect retained artifacts. `studio/tests/physics-location.browser.mjs` checks
algorithm/task URL persistence separately without starting training.

## Application navigation

RoboGoGoGo 0.24 places learning in **Train**, simulation and playback in
**Simulate**, and both histories in **Runs**. **Library → Models** manages
saved policies and imports. Older `/models/?train=...#online-training` and
`/workbench/?job=...` links remain available.
