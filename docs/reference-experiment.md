# Inspect a reproducible manipulation experiment

The primary reference is Panda Lift: public robomimic demonstrations → native
BC-RNN training in RoboPolicy → checkpoint-bound evaluation → a verified package
opened in RoboGoGoGo. The policy uses privileged simulator object state and robot
state. Camera images are for inspection, and Goal text does not change the task
or establish language following.

Follow [RoboPolicy's reference guide](https://github.com/RoboGoGoGo/RoboPolicy/blob/main/docs/reference-experiment.md)
for training, independent evaluation and package export.

## Run and inspect

1. Start `./robogogogo` or `make robogogogo/run` from the parent workspace.
2. Open **Packages**, install the exported ZIP and open its workflow. Locally
   trained RoboAgent candidates can also be opened from **Models → Trained locally**.
3. Confirm the checkpoint, Panda environment and native observation/action
   contract, then run the workflow. Dependencies are isolated from training.
4. Inspect the native task outcome, recorded cameras, state/action traces and
   diagnostic log. A completed job is not sufficient evidence of valid cameras.
5. Copy the workbench URL to reopen the exact saved graph and run in that workspace.

Inspect failed trials as well as successes. For another checkpoint, use
**Runs → Compare policy runs → Configure evaluation** with the same environment,
reset seeds and step cap. Keep state-only and vision/language claims distinct.
See [evaluation suites](evaluation-suites.md).

## Required evidence

The reference is usable when a fresh workspace can verify and load its portable
package, run the declared policy, save aligned episodes, and display correct
camera frames through playback. Reset and later frames must remain valid after
simulator cleanup; frame dimensions and changing image hashes alone are weak
checks. Old recordings are immutable and do not become repaired after a renderer
update: generate a new run and retain the original evidence.

The opt-in native rendering regression needs no checkpoint or network:

```sh
ROBOGOGOGO_NATIVE_ROBOMIMIC_DEFINITION=/path/to/verified/environment.json \
  PYTHONPATH=src MUJOCO_GL=egl /path/to/robomimic/bin/python \
  -m pytest --noconftest -q tests/test_robomimic_camera_native.py
```

Use the pinned native runtime and development pytest dependency. The test checks
framebuffer errors and identical views of a stationary state across garbage
collection, then repeats reset and stepping. Run browser playback validation
against the new completed native job with `studio/tests/native-playback.browser.mjs`.
No GitHub Actions or additional simulator support is required for these checks.

## Verified milestone

The [recorded reference check](validation/reference-experiment-v1.json) verifies
two fresh package installations, matching native/workbench outcomes, all 144
camera frames from three fresh episodes, and actual browser playback. It also
records the rendering regression failing before the fix and passing afterward.
The older camera-corrupted recordings remain available as historical evidence.

![Correct native Lift camera and playback in the workbench](images/reference-lift-verified.png)
