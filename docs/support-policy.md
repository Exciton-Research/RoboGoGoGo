# Reliability and support boundaries

RoboGoGoGo's core promise is to run a declared policy/environment pairing, retain
its evidence, and make the experiment inspectable and repeatable. A scene in the
library is not evidence that an arbitrary model can control that robot.

## What the release checks cover

| Capability | Current evidence | Boundary |
|---|---|---|
| Install and open the bundled workbench | Clean Python wheel, source archive and browser checks on Linux x86-64 | Node.js is needed only for frontend development |
| Native simulator expansion | Six executable backends; 112 scenes checked for reset, step, cameras and episode round-trip on Linux; [scope and evidence](simulator-backends.md) | Integration conformance does not supply task-solving policies; the optional RaiSim2 SDK remains unverified |
| Recorded workflow inspection | Offline self-test validates bundled archives, workflow jobs and report generation | It does not run fresh physics or model inference |
| CPU physical simulation and policy | Pinned UFACTORY xArm6 Reach, numeric-goal DDPG, PyBullet | One reach task; not language following or general robot competence |
| CPU Panda manipulation policies | Released RL Zoo TQC actors, Panda-Gym 3.0.7 / PyBullet 3.2.7; [contract and qualification](trained-panda.md) | Numeric-goal pushing and pick-and-place with simulator state; v1 checkpoint ported to v3, no language/image input |
| Trained assembly policy | Published Diffusion Policy Transformer, Panda ToolHang, pinned robosuite 1.4.1; see [the guide](trained-toolhang.md) | Full simulator state including assembly predicates; no language following or Sawyer transfer claim |
| Native VLA inference | Named OpenVLA, SmolVLA and π0.5 LIBERO recipes with pinned weights and declared Panda OSC contracts | Specific checkpoints/tasks; no automatic transfer across embodiments |
| Training-contract import | ACT with matching exported native contract and saved processors | Other architectures require a declared recipe or an explicit model-process adapter/runtime |
| Collection and comparison | Aligned native archives, LeRobot export, curated selections and fresh comparisons | Arbitrary language-goal success is unknown without an independent evaluator |
| Native platform checks | Linux x86-64; CUDA VLA checks on NVIDIA RTX A6000 | macOS and WSL installation paths are available but were not independently verified in this release |

Python and model-process interfaces accept other policies. Those integrations
remain experimental until their environment contract, dependencies and behavior
are exercised. A larger robot catalog does not change that support level.

## Dependency advisories

The [December dependency review](dependency-audit.md) found open advisories in
older optional Diffusers, Transformers and Torch pins. Current frontend and
application-package advisory checks do not cover those separate runtimes.
SB3 Panda now has a separately qualified Torch 2.13 replacement with matched
40-trial outcomes; [runtime update](trained-panda.md#qualified-runtime-update).
Other patched replacements require native policy/runtime qualification; this workbench
has not received a security clearance for broader deployment.

## Check an installation

Open **Settings → Installation and runtime checks**, or run:

```sh
robogogogo doctor
robogogogo doctor --json
robogogogo doctor --self-test
robogogogo doctor --runtime ufactory
```

From a checkout, `./robogogogo doctor` or `make doctor` uses the same local launcher.
`--workspace` selects the workspace to check. Doctor and `--check` can run while
a server holds that workspace's job lease. They do not acquire a second job lease.

The basic check verifies core imports, the bundled UI archive, workspace writes,
filesystem free space and runtime version metadata. Missing optional runtimes do
not make the base application unhealthy; workflows prepare them on demand. An
explicit runtime check imports its critical libraries in a bounded child process.
It does not load weights or start a robot environment.

The **recorded workflow self-test** uses the shipped OpenVLA recording. Its label
keeps archive/GUI health separate from fresh physics and policy competence.
**Open CPU physics and policy check** loads the xArm6 workflow for a real native
check. Its first run installs dependencies and downloads the pinned model/assets.

Diagnostic JSON has separate `core_ready` and requested-check `ready` results.
It includes software versions, check outcomes and GPU memory when
reported by the local driver. It excludes environment variables, credentials,
executable paths, source URLs and workflow logs. Nothing is uploaded. Logs remain
available separately in the local job history.

## After updating a running checkout

Restart the server after changing application code or bundled model recipes.
A running Python process keeps its imported model registry in memory; new files
on disk do not update that registry. Wait for active jobs to finish, press
**Ctrl+C** in the server terminal, then run the same launch command again.
Workflows, installed packages, recordings and environments remain in the workspace.

Qualified runtime profiles are also checked before an existing server is reused.
A profile change prepares a new runtime directory; the installer refuses to
mutate a preserved, superseded setup. Old recordings retain their original runtime
versions. A saved workflow rerun uses the current qualified default, so retain its
original interpreter and version receipt when reproducing an older runtime exactly.

A stale model registry produces an explicit restart message before new bundled
workflows are installed. The launcher also checks the existing catalog before
opening a reused server; an unhealthy catalog is reported instead of claiming
that the workbench is ready.

## Setup failure and repair

Managed setup records `robogogogo-runtime.json` inside each private environment.
A runtime becomes ready only after package installation, a dependency compatibility
check, import checks and a package-version inventory complete. Failed, interrupted
or malformed setup receipts cannot pass readiness based only on an app version.
Dependency changes since the last verified setup also require another setup check.
Adding a policy package without changing recorded dependencies remains allowed.

After an active setup stops, rerun the workflow to repair an incomplete environment.
Downloads and the environment are reused; recordings and checkpoints are not
removed. Concurrent setup of the same runtime is rejected with an explicit message.
Failure before environment mutation preserves an existing completed receipt.

Previous completed receipts are retained in `robogogogo-runtime-history` when an
environment is updated. New jobs attach the runtime's version/check receipt to
their artifacts. These inventories describe actual resolved packages; they are
not a promise that a future dependency resolver will recreate the same environment.
Keep release/checkpoint snapshots with experiments that must be reproduced.

## Compatibility and releases

Workflow JSON, episode archives, dataset contracts and evaluation specifications
have their own schema versions. Application updates must keep existing supported
v1 recordings and workflows readable. Optional metadata can be added without
rewriting old artifacts. A change in controller meaning requires a new contract,
not an automatic conversion based on vector size.

Checkpoint sources remain explicit: Hub commits are resolved, and local files
carry fingerprints. Runtime repair does not relabel modified model files as the
original checkpoint. Run/evaluation cancellation and restart preserve completed
evidence; interrupted work is visible and resumption is explicit.

Before releasing, maintainers run offline/core regression tests, persistent browser
checks, a clean package install, and native checks appropriate to changed adapters.
They verify the UI bundle and public package inventory. This repository does not
require CI workflow files to run those checks; the commands are documented in
[Development](development.md).

The next external beta milestone is five independent users completing installation,
one supported workflow, recording inspection and experiment export without help
from the maintainer. Their failures should become reproducible regression cases.
