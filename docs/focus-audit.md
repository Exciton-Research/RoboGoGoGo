# Execution and data-boundary audit — 2 December 2026

RoboGoGoGo has a clear responsibility: **execute declared robot environments and
compatible policies, collect experience, and make independent outcomes inspectable**.
RoboPolicy owns training and inference releases; the independent SDK owns portable
schemas and artifact identities. This supports the broader robot RSI/general
intelligence program without claiming that execution infrastructure establishes
learning or generalization.

The current workbench is suitable for controlled research with declared pairings.
Optional ML dependencies also have open advisory findings that require runtime
requalification before a broader release. It is not yet a turnkey policy library
for every listed scene. Native conformance,
trained task competence and independent user usability remain separate tests.

## Findings and changes

| Finding | Effect | Correction |
|---|---|---|
| A fresh browser selected the OpenVLA GPU workflow | First contact implied a large model/runtime setup before trying simulation | Default to the existing motion workflow; preserve prior drafts, runs and explicit model links |
| Simulator search matched a backend's serialized record | A task query could show another scene's image, dropdown and launch link | Match backend/task names and robot identities; filter the actual scenes and select a visible match |
| Filtered counts combined filtered backends with the full scene total | Search results overstated what was shown | Count matching scenes and label the full catalog as configurations, including the optional SDK entry |
| Robotics recordings inherited Gymnasium's version as the backend version | The primary version field did not identify Gymnasium-Robotics | Record the Robotics version as primary and keep Gymnasium/MuJoCo versions alongside it |
| Every Robotics scene claimed separate achieved/desired-goal observations | Flat Adroit observations were described incorrectly | Derive the scope from the native observation space |
| README mixed a pre-expansion release command with current features and repeated advanced guides before setup | A new installation could lack the advertised simulator selection | Lead with current checkout setup, the execution loop, support scope and data ownership; identify the older tag explicitly |

No environment package identity, episode encoding or SDK schema changed. Existing
recordings retain their original metadata; the corrected contracts apply to new
Robotics recordings. Policies, package definitions, runtimes, downloads, datasets
and experiment directories were preserved. No feature was removed.

## Dependency review

A follow-up advisory inventory found no known advisories in the current frontend
lockfile or the 28 queried PyPI packages in the application environment. The two
local application/SDK distributions were skipped by that service. Of 38 declared
exact-version framework pins, four have reported advisories: Diffusers 0.11.1,
Transformers 4.40.1 and Torch 2.7.1/2.8.0. These optional runtime findings remain
open. [Dependency evidence and required requalification](dependency-audit.md).

## What remains clear

- `TaskConfig` selects the native robot/task/sensors/controller; `EnvironmentSpec`
  publishes the observed runtime contract. Backends retain their native controls.
- Episode archives keep aligned observations/transitions and known/unknown
  outcomes. Replay can inspect them without importing a simulator.
- Native training datasets/checkpoints, resumable training state and portable
  inference releases have distinct purposes. The five package kinds remain
  environment, policy, pipeline, workflow and settings.
- Cloud DB/object-store/cache/queue implementation details stay outside portable
  payloads. The shared contracts do not imply a deployed cloud storage stack.
- Runtime discovery does not import physics or model frameworks. Browsing a
  scene does not install its runtime or begin execution.

The earlier audit confirmed that MetaWorld's `corner2` camera was authored with
inverted world-up. The subsequent camera repair now defaults to upright native
render-camera roll, records that choice and provides an explicit `native` mode.
All 50 MetaWorld previews were regenerated and reset/step checked; paired runs
retained identical physical state, rewards and success flags.
[Validation](validation/robot-catalog-camera-v1.json).

See [the shared standard](data-standard.md), [formats/storage](data-formats.md),
[native backends](simulator-backends.md) and [support boundaries](support-policy.md).

## Remaining quality limits

1. **Policy coverage:** the 101 configured manipulation scenes do not all have compatible
   trained policies. The four retained new executable backends have native I/O evidence;
   task-solving results require separately qualified checkpoints and evaluations.
2. **Machine coverage:** native evidence comes from this Linux workstation. GPU,
   graphics, cold compilation and upstream assets can still affect another
   machine. Setup receipts describe recorded checks, not proof of current runtime
   readiness. RaiSim2 requires an external SDK and remains unverified here.
3. **Code concentration:** `WorkflowEditor.tsx` is about 2,740 lines and still
   combines graph state, restoration, orchestration and node settings. That is
   a maintenance risk. Splitting these responsibilities should preserve the
   persistent browser checks; no broad refactor was mixed into this polish.
4. **Release clarity:** the expansion is available from source; v0.20.0 predates
   it. A later release needs its own versioned qualification. This audit does not
   publish a tag or claim that every backend is production ready.
5. **Independent onboarding:** automated browser checks are useful, but the
   [support policy's independent-user beta criterion](support-policy.md) is still
   outstanding. The audit does not establish that new users can complete every
   workflow without help.

## Local verification

The [validation record](validation/focus-audit-v1.json) contains the exact scope:
359 current-product Python regression cases, 16 frontend unit cases, native
conformance for all 13 Robotics scenes, browser first-run/search/restoration checks,
six backend launch links, a fresh 400-step drone recording with seek/playback and
a 400-step default UR5e motion workflow with two-camera recording.
TypeScript, formatting, source lint, frontend build and newly built wheel/source
archive inventory checks also passed. A pre-existing Starlette test-client
warning remains.

Browser checks use a separate workspace. Source tests exclude the retained
historical files listed in `tests/retired_tests.json`. An initial type check raced
the frontend build's generated files; the sequential check passed. An initial
non-isolated package build lacked setuptools; the isolated build and its new
artifacts passed. Historical distributions were retained and excluded from the
current artifact check.

Reproduce the UI checks against a disposable local server with
`studio/tests/focus.browser.mjs` and `studio/tests/simulators.browser.mjs`.
Set `ROBOGOGOGO_GUI_BASE_URL`, `ROBOGOGOGO_TEST_OUTPUT` and, if needed,
`PLAYWRIGHT_CHROMIUM_EXECUTABLE`. The first script starts no simulation jobs;
the second executes a native drone recording. Native contract checks use
`scripts/check-simulator-backends.py --backend gym-robotics --output <new-directory>`.
