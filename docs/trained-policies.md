# Run a policy you trained

Open **Models → Trained locally**, find your trained candidate, and click
**Run simulation**. RoboGoGoGo loads its saved weights, robot, environment and
controls, then opens the new run with camera feedback and recording playback.
No workflow file import or environment selection is needed.

![Trained policies with their saved Panda/Lift binding and Run simulation buttons](images/trained-policies.png)

Each card shows the source run, training seed, update count and saved evaluation.
A candidate remains available even if the improvement round retained its parent.
The saved evaluation is previous evidence; each simulation creates a fresh run.
Use **Open in workbench** when you want to inspect or edit the generated graph.

## Which policies appear

In a source workspace with sibling RoboAgent and RoboPolicy repositories, the
library automatically reads:

- Completed RoboAgent runs under `../roboagent/runs/*/report.json`.
- Prepared RoboPolicy releases under `../robopolicy/runs/releases/*/*/release.json`
  that record their training seed.
- This workbench workspace's `training/*/report.json` and
  `models/local/*/*/release.json` folders.

Paths above are relative to the RoboGoGoGo checkout unless described as workbench
workspace paths. Additional RoboAgent run roots can be supplied through the
`ROBOGOGOGO_TRAINING_ROOTS` environment variable, separated by the operating
system's path separator. A packaged installation without sibling repositories
uses its workbench workspace and any explicitly configured training roots.
Click **Refresh trained policies** after a new round completes.

Raw RoboAgent candidates currently use its native robomimic export/inference
route. Portable releases use the existing verified-release adapter. No model
weights are loaded, no trainer is started, and no model is downloaded by browsing
the library. Opening a native candidate invokes RoboPolicy's workflow exporter
in its saved interpreter. Running may prepare the matching simulator runtime.

## Identity and unavailable policies

The library verifies the completed round and plan fingerprints, the checkpoint
metadata receipt, checkpoint bytes and environment bytes. Failed, incomplete or
changed runs cannot supply a runnable policy. Verification issues are shown in
the library; a missing training interpreter leaves the card visible with an
explanation. The selected checkpoint is never replaced with a parent or a random
controller to make a run succeed.

Existing training artifacts remain in place. Opening a policy saves a generated
graph through the workbench's existing imported-policy store; it does not rewrite
the training report or move weights. Native candidate paths and interpreters must
be accessible on the machine running the app. Use a prepared portable release
and the existing **Import another checkpoint** flow when transferring models
between machines. This local discovery does not implement a cloud model registry.

## Validation

The browser test discovered both real Lift candidates, opened candidate 00, ran
a new native simulation from its Models card, played the recording and sought
to its final frame. Lift succeeded in 46 steps. The recorded policy reported
checkpoint SHA-256 `39e73671efcc7da10a1ae6db438fcf5e28270d395fde9fdd6a747febe2be9d5b`,
matching the newly trained candidate rather than its parent. Desktop and mobile
layouts were inspected; the final camera showed the robot holding the cube.
[Validation record](validation/trained-policy-ux.json).

Local checks: 26 Python tests, 11 frontend tests, TypeScript checking, the
production build and the real browser flow. To repeat the browser check against
a prepared local workbench, set `ROBOGOGOGO_GUI_BASE_URL` and run
`npm run test:trained-policies` from `studio/`.

Opening a workspace preserves completed job metadata rather than rewriting every
record. Interrupted active jobs still receive their recovery status. The normal
workspace was reopened with 104 existing run records and both trained candidates
available; 46 job-engine, recovery and headless-workflow regression checks passed.
