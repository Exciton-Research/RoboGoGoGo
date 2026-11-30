# Model releases and a dependable simulation workbench

robogogogo provides the execution and inspection side of an open robot-learning
workflow: select an environment, load a compatible policy, run a declared
protocol, inspect failures and export recordings for learning elsewhere.
Model training and publication can happen independently in other tools.

## Connect a published model

[robopolicy](https://github.com/Exciton-Research/robopolicy) v0.4.0 can prepare a
portable inference bundle with safetensors, a model card, dataset provenance,
checkpoint-bound results and a `workbench.json` compatibility binding.

```sh
robopolicy release fetch --repo-id YOUR_ORG/MODEL --revision COMMIT_SHA \
  --output models/my-policy --max-gb 1
robopolicy release workflow --release models/my-policy --output runs/workflow.json
```

The CLI remains available for external/native tools; add `--evaluation` when
generating a workflow to run every recorded seed instead of one demonstration.

In robogogogo v0.19.0, open **Models → Hugging Face model releases**:

1. Enter a public Hub `owner/model` and tag or commit. Alternatively, select a
   prepared release directory on this server. Set a download budget.
2. Click **Inspect release**. Inspection reads the manifest, provenance, evaluation
   scope and exact native binding. Remote inspection does not download weights;
   a local release is fully checked. The Hub revision resolves to an immutable SHA.
3. Click **Add to model library**, then **Download model**. A background job shows
   progress/logs and supports cancellation. The library persists across restarts.
4. For a supported release, click **Open simulation workflow**, then run it.
   The workflow includes the native robot/environment, editable default Goal,
   verified policy, 400-step simulation and playback report. Model download and
   isolated native runtime setup happen automatically if needed.

The current automatic execution adapter supports robomimic safetensors with
robomimic 0.5.0, robosuite 1.5.1 and MuJoCo 3.3.7. It supplies inference code
inside robogogogo's own managed runtime; no robopolicy installation, training stack
or manual interpreter path is required. All files are checked against the pinned
release manifest before use. Corrupted cached models fail verification; restore
or remove the indicated cache directory and download again.

Unpaired releases, including the current SO-100 ACT bundle, can be downloaded
and used with native tools; the GUI does not invent a compatible simulator.
An instruction card does not make a task-specific state policy language-aware.
The initial project bundles remain local pending Hugging Face authentication;
proposed Hub names are not yet advertised as downloadable published models.

The library displays the downloaded local path. To fine-tune it, use robopolicy's
independent backend environment and `robopolicy upstream train --init-release
<local-path> --recipe <recipe> --dataset <verified-data> --output <new-run>`.
This starts a new optimizer with the published weights and records parent hashes.
New models need their own evaluation; they do not inherit the parent's score.

No workflow with the publisher's absolute filesystem paths is distributed in
the bundle. The weights repository supplies data/metadata, while the installed
runtime supplies execution code. File hashes and a pinned Hub commit identify
the actual model version. An unsupported binding, such as the current SO-100 ACT
checkpoint, stays explicitly unpaired and remains usable through its native tools.

## What makes an integration dependable

Every advertised pairing should establish these properties:

| Property | Evidence |
|---|---|
| Reproducible runtime | Pinned simulator, assets, controllers and model-processing versions; setup receipt |
| Reproducible reset | Recorded seeds and initial-state/observation hashes |
| Correct control | Declared units, reference frame, gripper convention, frequency and action horizon |
| Correct observations | Named state fields, cameras, preprocessing and provenance of privileged state |
| Real execution | Camera frames and recorded actions/states advance with native physics |
| Trustworthy outcomes | Native task criterion; unsupported custom goals remain unknown |
| Comparable evaluation | Same tasks, seeds, step caps, model identities and observation/control contracts |
| Reusable data | Portable episodes and exports that preserve task/action/camera semantics |

These are acceptance criteria for a supported recipe, not universal properties
of every custom environment somebody can import. A backend loading successfully
does not establish that a particular model can control its robots.

## Current concrete evidence

A BC-RNN state policy trained on public robomimic Lift data was exported from a
native training checkpoint to inference-only safetensors. Through robogogogo's
native environment and separate model process, it reproduced all 20 reference
outcomes and per-trial step counts: 19 successes and one failure at a 400-step
cap. The model uses privileged object observations and does not interpret language.
This establishes one seeded manipulation integration, not general VLA transfer.
The test reused the same seeds for interface parity; the trial count is not doubled.

## Improvements to prioritize

1. **Versioned task suites.** Give suites persistent IDs with tasks, assets,
   reset seeds, camera settings, horizons and evaluators. Compare models only on
   matching protocols; distinguish offline loss, simulated success and unknown goals.
2. **More complete manipulation recipes.** Add public datasets and verified
   policies for additional tasks, then language-conditioned policies, bimanual and
   mobile manipulation. Each pairing should ship a working example and tests.
3. **Controlled variation.** Add held-out layouts, object assets, camera/light
   changes and dynamics variations with explicit seedable parameters. Retain the
   nominal benchmark separately so a changed environment does not silently change
   the meaning of a published score.
4. **Failure-driven collection.** Select failed/uncertain episodes, export them
   with model/task provenance, train in an upstream framework, and compare the
   resulting checkpoint on a fresh declared protocol.
5. **Visible execution health.** Report model loading, inference latency, physics
   steps, camera timestamps and recording progress. Separate low model motion,
   incompatible control and execution failures instead of presenting all as task failure.

The next useful capability milestone is a public-data language-conditioned
policy on a matching manipulation task, with instruction interventions and
multiple training seeds. More robot names become useful when their full
observation/control/data/evaluation path is verified and documented.
