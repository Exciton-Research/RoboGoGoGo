# Validation records

Each report records checks against the named application or library version.
These historical reports are retained as evidence, including reports of apps
removed in later releases. They are not a list of currently available features.
Use the main README and current guides for commands and capabilities.

The [Panda policy expansion](sb3-panda-v1.json) records 40 fresh CPU episodes
for two released RL Zoo TQC actors ported to Panda-Gym v3, native success/failure
outcomes, policy identities and browser playback. It adds two learned-policy
scenes beyond the earlier platform audit.

The [native platform audit](native-platform-audit.json) records successful integration
checks for all 36 shipped presets and 11 workflow templates. Its task outcomes
and prior attempts are retained separately from execution status.

The final app checks also cover [all run links on the reloaded API](reloaded-api.json),
[seven native model recordings in the browser](native-playback-browser.json) and
[restorable selection URLs](workbench-location.json).

The current native platform audit uses the running local workbench API. From the
repository root, with the app already running:

```sh
.venv-workbench/bin/python scripts/audit-workbench.py --skip-models --steps 2 --output runs/platform-audit/native-matrix.json
.venv-workbench/bin/python scripts/audit-workbench.py --models-only --steps 400 --output runs/platform-audit/policy-matrix.json
```

The script checks every shipped preset/template, submits real native jobs, and
validates recorded camera frames through the API. Reusing an output file resumes
recorded jobs and skips passed cases. Use `--retry-failed` after correcting a
failure, or `--case workflow/pi05-libero` to select a case. Template seeds are
preserved unless explicitly overridden with `--seed`. These checks create runs
and may download missing dependencies, assets or weights.

To check existing native recordings in the built UI, supply completed job IDs:

```sh
cd studio
ROBOGOGOGO_TEST_JOB_IDS=<job-id>,<another-job-id> node tests/native-playback.browser.mjs
```

The browser check seeks the beginning, middle and end, switches cameras, then
checks visible image/counter stability while frames advance. Set
`PLAYWRIGHT_CHROMIUM_EXECUTABLE` when using an existing Chromium installation.
The reports distinguish successful integration from the native task outcome;
short environment rollouts do not establish task competence.
