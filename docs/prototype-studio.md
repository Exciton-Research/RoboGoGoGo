# Optional RG Mobile Duo prototype Studio

This guide covers the earlier reference robot design and its integration tools.
For general robot/VLA workflows, start with the [main workbench](visual-workflows.md).
The prototype is one optional entry in the app's **Examples** page.

```sh
.venv/bin/robogogogo-studio
```

Open `http://127.0.0.1:8767/simulation/`. The prototype overview remains at
`/workflow/`, telemetry at `/hardware/`, and command tests at `/execution/`.
Use `--port` for a different port. The default leaves the main workbench on 8765
and standalone Panda demo on 8766 available at the same time.

## Your first session

For object loading, target collection, recording/replay, and policy integration,
follow the [Panda workbench guide](demo.md). To use the original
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

Follow the **[step-by-step Studio guide](getting-started.md)** for motion
controls, camera capture, recording, exports, and the command test console.
Debug movement controls end the current episode; start a new one before recording
again.

![Workflow overview showing the available stages and an aligned episode validation](images/workflow.png)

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

See **[development and verification](development.md)** for the two-server
development loop, package ownership, targeted tests, and screenshot regeneration.
