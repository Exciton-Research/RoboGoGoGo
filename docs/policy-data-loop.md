# Import a policy, collect evidence and retest

## Start with a working pairing

In **Models**, choose **DDPG · xArm6 Reach → Use model workflow**. The environment,
model, adapter, Goal, live viewer and 400-step simulation are connected already.
Click **Run workflow**. First use installs a private Python 3.11/PyBullet/CPU
runtime and downloads the source assets and 26 MB vendor checkpoint. Later runs
reuse them. No system packages, GPU driver changes or account are required.

This is a goal-conditioned **state policy**, not a VLA. Its input is the native
sampled numeric target, end-effector position and velocity; RGB is recorded for
viewing, not used by the policy. Its three normalized actions specify world-frame
end-effector displacements scaled by 0.05 metres at 25 Hz. The gripper is blocked.
The native reach criterion uses a 0.05 m distance threshold. Editing the Goal text
is allowed but does not reposition the numeric target or teach language following.
Seeds select fresh native target positions. Episodes terminate on native success
or the configured step cap. The original vendor Gym registration uses a 50-step
TimeLimit; this wrapper retains native per-step physics and uses the workbench cap.

The [vendor model](https://huggingface.co/UFACTORY-Developer/ddpg-XArm6Reach-v3/tree/afe6746bdd66fe0c2e69785018ad96060405f9a1)
and [simulator source](https://github.com/xArm-Developer/uf-gym/tree/5d93e0419193bfed8a7cefc7bbe9b045a650f049)
are pinned independently. Their MIT licenses remain with the downloads.
The source ZIP and checkpoint have SHA-256 checksums. Only tensor weights are
extracted with PyTorch's restricted `weights_only` loader, then run as a NumPy
actor; executable checkpoint metadata is not deserialized. This recipe accepts
only its reviewed vendor checkpoint. Custom models use their own declared adapter.

Linux CPU integration checks reached the native target in all 20 seeds 0–19,
in 6–13 steps with a 400-step cap. Four fresh recorded workflow trials (seeds 0–3)
also reached it. Zero-action controls (seeds 0 and 1) ran 400 steps without reaching
the target. These are software integration checks on one reaching task, not a
benchmark ranking, language-following claim or evidence of general-purpose control.

## Bring a checkpoint

Open **Models → Import and check your policy**:

1. Choose a public Hugging Face model ID or a directory on the execution server.
   A local path means the machine running robogogogo, including when your browser
   connects remotely. Select a snapshot containing `config.json` and its weights.
2. Select an adapter profile. Existing VLA profiles require their training robot,
   camera layout, native actions and saved normalization. Arbitrary WMA/VLA IDs
   are not automatically executable; use a custom Python/model-process adapter
   when their interfaces differ.
3. For an ACT checkpoint, select **ACT checkpoint with training
   dataset contract** and import the `robogogogo.json` exported with its training
   data. This portable contract records sensors, action units/bounds, controller
   meaning, robot and rate. Its input/output shapes are checked against the model.
   Other architectures require a declared model recipe or an explicit local
   model process with their required dependencies.
4. Choose an environment and device. An environment TaskConfig JSON can be
   imported when it is not in the scene catalog.
5. Click **Inspect checkpoint**. This reads bounded JSON metadata and filenames,
   not weights or repository code. Public Hub revisions resolve to immutable
   commits. Safetensors, saved processor pipelines and their referenced normalization-state
   files must be present. Inspection checks JSON and file references without
   deserializing tensors.
6. Click **Create policy workflow**, then **Open imported workflow**. Edit the
   Goal directly in its node. The optional **Run 20-step interface check** creates
   a normal tracked job. It may download weights and initialize physics; follow
   its logs and recording. The form also shows live check progress and prevents
   duplicate check submissions while one is active. Twenty steps test execution,
   not task competence.

Changing only the environment or device reuses the inspected checkpoint metadata.
Create a new workflow to apply those settings. Changing the checkpoint source,
revision, adapter profile or training contract requires another inspection.

The saved workflow pins the inspected Hub commit. Custom/local checkpoints remain
**unverified** even when their interface matches a validated recipe. Local files
can change; archive the actual checkpoint with your experiment. New local model
runs and LeRobot workers record file SHA-256 fingerprints. Matching dimensions
does not prove action semantics or training embodiment. The generic LeRobot worker
checks the exact recorded native contract before inference and rejects mismatches.
ACT is labelled a state/image policy rather than a language-following VLA.

Import does not run arbitrary Hub Python code. These profiles load safe tensor
weights using the installed adapter implementations and saved processors. The
existing explicit Python/process policy nodes remain available for other models.

## Inspect evidence before interpreting failure

After a run, open **Run evidence and diagnostics** below its recording. Findings
link to exact replay observations. Offline HTML reports include the same analysis;
their camera samples are labelled when the nearest sampled image is displayed.

The report separates native task completion, unknown outcomes, measured physical
motion, command magnitudes and execution errors. Physical motion uses recognized
robot position channels; generic `state_i` fields, clocks, previous commands and
target coordinates do not count as robot movement. Absolute position targets are
not flagged as near-zero delta commands. The numeric thresholds are measurements
in native units, not a diagnosis of policy quality.

Native grasp indicators are recorded as separate transition diagnostics when
available (currently ManiSkill's `is_grasped` info field). They are never added to
policy observations. Detected grasp/release steps can be replayed; release may be
intentional. Old episodes and environments without that indicator explicitly say
grasp is unmeasured. A failed task alone does not establish a missed grasp, and a
custom language goal has no independent completion evaluator.

## Curate and export

Open **Datasets**, choose runs and select episodes. Selections persist across run
choices. Native failures and unknown outcomes can be selected deliberately; add
quality notes explaining why. Click **Save immutable selection**.

Each selection pins source run IDs, recording paths and SHA-256 hashes, along with
instructions, seeds, outcomes and notes. Only registered recording artifacts can
be selected. The robot, action semantics/bounds, state fields, cameras, backend
version and control rate must match across the selection. Tasks may differ.
Changed source files are rejected rather than silently re-exported.

Click **Export local LeRobot dataset**. This creates a normal job with progress,
logs and dataset metadata/provenance links. The complete dataset directory is
reported in its provenance. Current/next observations remain aligned with actions.
The selection manifest accompanies the export job and keeps annotations separate
from measured simulator outcomes. Data and model caches remain local; nothing is
uploaded to the Hub.

## Retest an updated checkpoint

Train or fine-tune using your preferred training tools and the exported dataset.
Keep its `robogogogo.json` with the checkpoint. In the saved selection click
**Test updated checkpoint**. The import form loads that environment and training
contract. Inspect/import the updated model, then click **Compare original and
updated checkpoint**.

Compare opens a resolved evaluation draft with the original source policy and the
updated policy, the selected environment, seeds 0 and 1, and a 400-step budget.
The resolved policies, environments, seeds and budget open for review automatically.
Validate it and run fresh trials. It reruns the original policy; it does not compare
new inference against an old recording. A selection from a bundled replay uses
an explicitly named zero-control baseline because that replay has no runnable
original policy. For selections spanning policies/tasks, the first selected source
supplies the initial comparison policy/environment; export the evaluation JSON to
expand the matrix as needed.

Coverage, errors, unknown outcomes and native successes remain separate. Retesting
can show that a checkpoint executes yet fails every task. The export/import/retest
path was exercised with two real xArm6 episodes (25 transitions) and a deliberately
untrained ACT fixture. Both ACT trials completed without execution errors and
reached no targets; the original controller reached both. This verifies plumbing,
not an improvement produced by training.


## Keep the original checkpoint reproducible

Retesting freezes the original Hub checkpoint to the commit recorded by its model
worker, even if the original graph used a moving branch such as `main`. For local
model and LeRobot checkpoints, files are checked against the original run's SHA-256
fingerprints. The check includes model weights, saved normalization states and
checkpoint JSON. The baseline graph retains those expected fingerprints, and the
worker checks them again before loading weights. Replacing weights in place,
including a same-size replacement after preparing a draft, produces an explicit
error rather than a comparison falsely labelled as the original policy.

Keep fine-tuned checkpoints in new directories. If the original snapshot was
replaced, restore it or run the current checkpoint as a new baseline and curate a
new selection. Older local runs without file fingerprints must be rerun once.
External Python factories and arbitrary model processes still require their own
versioned code/weight artifacts; this check cannot freeze their dependencies.

The 0.14.1 browser walkthrough used the cached, trained SmolVLA LIBERO checkpoint
as a local import. Two seed-0/1 episodes reached the native task in 76 and 151
steps and exported as a two-camera, 227-transition LeRobot dataset. A fresh
original/imported comparison repeated both seeds for each policy: all four trials
reached the native task without execution errors. Both sides used unchanged
weights. This validates the workflow and does not establish training improvement
or general-purpose robot performance. [Validation record](validation/workbench-0.14.1.json).
