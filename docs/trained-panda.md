# Run pretrained Panda pushing and pick-and-place

Open **Models**, find **RL Zoo TQC · Panda Push** or **RL Zoo TQC · Panda Pick and
place**, choose **Use model workflow**, then **Run workflow**. The matching Panda
robot, task, observation adapter and CPU model runtime are already selected.
The same starters are available in **Examples** and **Templates**. Use the current
source checkout; the existing v0.20.0 release tag predates these starters.

The first run installs an isolated Python 3.11 runtime and downloads about 11 MB
of source tensors per policy; runtime dependencies, including CPU PyTorch, are
additional. It uses PyBullet's software Tiny renderer and requires no GPU.
Existing simulator runtimes, downloads and recordings are retained.

After execution, use **Play recording**, seek to a frame, inspect native task
feedback or open the generated report. A completed workflow can contain a failed
robot attempt: check the episode's native success result, not only job status.

![Pretrained Panda policy holding the cube near its elevated numeric target](../studio/public/examples/panda-pick-place.jpg)

The illustrated pick-and-place starter uses seed **3**: its target is approximately
0.180 m high, and the recorded successful final object height was 0.164 m. Native
success allows a distance of less than 0.05 m. This selected illustration verifies
lifting; it is separate from the multi-seed qualification below. Pushing starts
at seed **0**. Change the rollout seed to test another sampled numeric target.

## Policy and simulator contract

These integrate released **Stable-Baselines3 / SB3 Contrib TQC** actors into native
**Panda-Gym** simulation. They are goal-conditioned state policies. Inputs include
end-effector position/velocity, object pose/velocity, achieved and desired XYZ
goals, and remaining episode time. Pick-and-place also uses gripper width.
Object state comes directly from the simulator. RGB is recorded at **480 × 320**
for inspection; it is not policy input. Editing the Goal node changes recorded
text but does not change the sampled numeric target or policy behavior.

| Contract | Push | Pick-and-place |
|---|---|---|
| State values | 25 | 26 |
| Native action | XYZ end-effector deltas | XYZ deltas + gripper-width delta |
| Position scale | 0.05 m per normalized command | 0.05 m per normalized command |
| Gripper scale | Fixed closed gripper | 0.2 m per normalized command |
| Controller | Native Panda inverse kinematics, world-frame XYZ, fixed orientation | Same |
| Rate | 25 Hz | 25 Hz |
| Time feature | `1 - step / 50` | `1 - step / 50` |
| Native outcome | Object/target distance below 0.05 m | Same |

The canvas retains the common **400-step requested cap**. These native tasks end
by **50 steps**, preserving the policy's time feature and original horizon.
Raising the canvas cap does not extend the native task. Robot, native task,
feature ordering, action units, controller, timing and runtime versions are
validated before inference. An equal action-vector size on another robot is not
a compatible control contract.

The pinned runtime uses Panda-Gym **3.0.7**, PyBullet **3.2.7**, Gymnasium **1.2.3**,
Stable-Baselines3 and SB3 Contrib **2.7.0**, and PyTorch **2.13.0** CPU. The publisher
trained the checkpoints on **Panda*-v1**; this workbench executes **Panda*-v3**.
This is an explicitly tested port, not a reproduction of the publisher's original
benchmark environment or score.

## Qualified runtime update

Current source selects a separate **PyTorch 2.13** runtime. Checkouts use
`runs/workbench/.venv-sb3-panda-torch213`; managed installations use
`<workspace>/environments/sb3-panda-torch213`. The previous `.venv-sb3-panda` and
`environments/sb3-panda` directories are preserved for older experiments. Fresh
workflow runs use the qualified replacement; replay retains each recording's
original runtime metadata.

Both checkpoints were rerun across seeds 0–19. Source/converted weight hashes,
configuration bindings, numeric targets, individual native outcomes and step
counts match the retained qualification: **17/20** Push and **18/20** Pick-and-place.
The [runtime update evidence](validation/sb3-torch213-v1.json) separates dependency
checks, native policy tests, fresh trials and browser execution. This is runtime
compatibility evidence, not an improved policy or an upstream benchmark reproduction.

After updating a running checkout, wait for active jobs to finish and restart its
server. The launcher rejects a process with an older runtime configuration, and
setup refuses to overwrite a preserved environment with a different profile.
The replacement prepares automatically on its next workflow run. It does not
retrain, relabel or replace the checkpoints.

## Recorded qualification

The original Torch 2.7.1 qualification is retained below. The Torch 2.13 update
reproduced these per-seed results on the same Linux workstation.

On this Linux CPU workstation, **20 seeds (0–19) per policy** produced:

| Policy | Native successes | Native failures | Recordings |
|---|---|---|---|
| Push | **17/20** | Seeds 5, 6, 13 | 20 |
| Pick-and-place | **18/20** | Seeds 12, 16 | 20 |

Pick-and-place succeeded on **6/6 elevated-target trials** (target Z above 0.05 m).
Twelve targets were at table height and two more were within 0.05 m of the
table. Both workflow jobs completed all 40 episodes without execution errors;
five robot attempts failed the native task. See the
[validation record](validation/sb3-panda-v1.json) for per-seed outcomes, source and
actor fingerprints, archive checksums and local check commands.

To repeat the qualification from a checkout, choose a **new** output directory:

```sh
.venv-workbench/bin/python scripts/check-panda-policies.py \
  --output runs/validation/panda-qualification-new
```

To gate a runtime change against a retained report, add
`--compare-to /path/to/previous/validation.json`. A changed checkpoint/binding,
missing or duplicated seeds, changed numeric targets, outcomes or step counts
fails qualification after preserving its report. An explicitly selected seed
subset can be compared with the corresponding reference trials.

The default is seeds 0–19 for both policies. Repeat `--seed` to select a smaller
set, or use `--recipe sb3-panda-push`. Normal managed setup and downloads apply;
`--timeout` sets the seconds allowed per workflow. All attempts, including native
failures, remain in the output workspace with a `validation.json` summary.

The validation uses fresh simulators and fresh policy processes for every seed,
deterministic CPU inference, native success feedback and complete episode
recordings. The first, middle and final camera frames are checked for dimensions
and changing pixels. Failed attempts are retained alongside successes. These
small software trials do not establish visual control, language following,
transfer to other robots, physical deployment or recursive self-improvement.

An earlier exploratory probe reused a simulator across seeds. It found only
**3/20** successes for the released sliding policy; sliding is excluded from the
recommended starters. That probe has a different reset lifecycle and is not
merged into the fresh-simulator qualification.

## Model provenance and storage

| Policy | Publisher checkpoint | Pinned revision |
|---|---|---|
| Push | [sb3/tqc-PandaPush-v1](https://huggingface.co/sb3/tqc-PandaPush-v1) | `f8752b455835270765c0f7b7d8a9d07d854b416e` |
| Pick-and-place | [sb3/tqc-PandaPickAndPlace-v1](https://huggingface.co/sb3/tqc-PandaPickAndPlace-v1) | `b1c430a05d0e9c229028f0bcd2f7a8abd0986315` |

Only the checksum-pinned `policy.pth` tensor file is downloaded. PyTorch's
restricted `weights_only=True` loader extracts actor tensors into local
`actor.safetensors`; serialized Python model objects, replay buffers and training
optimizers are not loaded. Inference uses the upstream SB3 Contrib Actor class.
Parity checks compare its deterministic actions with the publisher architecture.
Each job retains source and converted-actor SHA-256 identities, source/execution
environment IDs and the native controller contract.

Downloaded source tensors use the local Hugging Face cache. Converted actors
are stored below
`<workspace>/models/<recipe-id>/<revision>/`. Per-job model provenance is below
`<workspace>/jobs/<job-id>/model/`; aligned episodes and reports are below that
job's `simulate/` and `inspect/` directories.
Managed runtimes live below `<workspace>/environments/`, or reuse the checkout's
matching `runs/workbench/.venv-sb3-panda` runtime. No weights are committed here.
The five bundled packages contain policy recipes, environment settings and
workflows; they do not redistribute checkpoints or change the shared data schema.

[Panda-Gym](https://github.com/qgallouedec/panda-gym),
[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) and
[SB3 Contrib](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib)
provide the upstream environment and policy implementations. Their source code is
MIT licensed. The checked publisher model cards do not declare an explicit
checkpoint license; follow their current terms. RoboGoGoGo's package metadata
license does not relicense downloaded weights or assets.

These skills add recorded experience and failure cases for the broader acquisition
and adaptation program. RoboGoGoGo executes and inspects them. RoboPolicy has no
TQC/Panda-Gym training backend in this milestone; no new training or learned
improvement result is claimed. A useful next experiment would test whether
recorded failures help acquire and retain a skill on held-out conditions against
a frozen parent and a matched fixed learning procedure.
