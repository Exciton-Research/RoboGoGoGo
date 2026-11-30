# Model releases and a dependable simulation workbench

robogogogo provides the execution and inspection side of an open robot-learning
workflow: select an environment, load a compatible policy, run a declared
protocol, inspect failures and export recordings for learning elsewhere.
Model training and publication can happen independently in other tools.

## Connect a published model

[robopolicy](https://github.com/Exciton-Research/robopolicy) v0.3.0 can prepare a
portable inference bundle with safetensors, a model card, dataset provenance,
checkpoint-bound results and a `workbench.json` compatibility binding.

```sh
robopolicy release fetch --repo-id YOUR_ORG/MODEL --revision COMMIT_SHA \
  --output models/my-policy --max-gb 1
robopolicy release workflow --release models/my-policy --output runs/workflow.json
```

Run the commands in the model's backend environment. Import the generated JSON
using **Import workflow JSON** in the workbench toolbar. The model interpreter
and artifact locations are resolved on this machine. Add `--evaluation` to run
every recorded evaluation seed instead of one demonstration. robogogogo v0.18.0
supports the current robomimic binding through its isolated native runtime.
Fetching and workflow generation are currently CLI operations; the Models GUI
does not yet provide a dedicated published-release import form.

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

1. **Release discovery in Models.** Accept a pinned Hub release, display its
   robot/controller/observation requirements and evaluation scope, then materialize
   a compatible graph. Keep unverified combinations available as explicit research
   experiments, with their limitations visible.
2. **Versioned task suites.** Give suites persistent IDs with tasks, assets,
   reset seeds, camera settings, horizons and evaluators. Compare models only on
   matching protocols; distinguish offline loss, simulated success and unknown goals.
3. **More complete manipulation recipes.** Add public datasets and verified
   policies for additional tasks, then language-conditioned policies, bimanual and
   mobile manipulation. Each pairing should ship a working example and tests.
4. **Controlled variation.** Add held-out layouts, object assets, camera/light
   changes and dynamics variations with explicit seedable parameters. Retain the
   nominal benchmark separately so a changed environment does not silently change
   the meaning of a published score.
5. **Failure-driven collection.** Select failed/uncertain episodes, export them
   with model/task provenance, train in an upstream framework, and compare the
   resulting checkpoint on a fresh declared protocol.
6. **Visible execution health.** Report model loading, inference latency, physics
   steps, camera timestamps and recording progress. Separate low model motion,
   incompatible control and execution failures instead of presenting all as task failure.

The next useful capability milestone is a public-data language-conditioned
policy on a matching manipulation task, with instruction interventions and
multiple training seeds. More robot names become useful when their full
observation/control/data/evaluation path is verified and documented.
