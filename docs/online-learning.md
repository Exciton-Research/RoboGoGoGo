# Train through interaction

Open **Train** to train native robosuite or
Gymnasium-Robotics manipulation policies without demonstration datasets. A scene
in **Simulators** links directly to its training selection. RoboGoGoGo owns native
physics, resets, reward/success semantics and recording; RoboPolicy owns SAC/HER or TD-MPC2,
replay, optimizers and resumable checkpoints. The SDK owns the shared requests and
portable state/action binding.

Choose the robot task first; the page shows its scene and original goal. Then
choose a setup check, a longer learning experiment or a custom practice budget.
Review the robot, starting policy, budget, compute and expected outputs before
pressing **Start training**. Algorithms, workers, random seeds, reward options
and physics settings stay under **Advanced settings**. A setup check verifies
the training path; it does not establish useful task learning.

The experiment opens at its own `/train/?run=<id>` link. It shows preparing,
practice and saving states, actual before/after task evaluations, and saved
progress. **Continue from checkpoint** adds the stated number of practice actions
to the saved checkpoint, in a new experiment. **Run checkpoint in simulation**
appears near the top for completed policies and verified stopped checkpoints,
with the matching robot/environment selected automatically. Chart.js loss curves
use recorded interactions, optimizer updates or elapsed time; metric selection,
axes and scale remain in the URL. PNG, plotted CSV, raw metrics and experiment
JSON exports retain the research context. Logs and request details remain
secondary. [Research views and checkpoint testing](research-interface.md).
The setup URL preserves its settings and review step across reloads.

Completed runs export the exact actor and its independent evaluation. Use
**Advanced editor** to inspect the graph or **Run checkpoint in simulation** to record the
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

## Guided training qualification

The [0.25 user-experience record](validation/training-experience-0.25.json) covers
real simulation learning, validated before/after evaluations, stop/save, exact
additional-budget continuation, exported policy execution and playback. It also
checks existing training history, legacy links, invalid settings, copied review
URLs and mobile layouts. Task-learning failures remain visible.
