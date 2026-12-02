# Evaluate policies across environments and seeds

Open **Runs → Compare policy runs**, then **Configure evaluation**. Select the
environments and policies, enter distinct seeds and a step budget, and click
**Validate evaluation**. The default budget is 400 steps per episode.

Validation expands every policy/environment pairing and checks its workflow
before any simulator starts or model weights download. Incompatible combinations
identify the policy and environment that need a different adapter. Configuration
validation checks local checkpoint layout and architecture before simulator setup.
It cannot establish that an arbitrary custom model can solve a task.

Click **Run evaluation** to execute cases sequentially through the ordinary
workbench job engine. The page shows current case progress, scheduled coverage,
known outcomes and execution errors. Evaluations continue while visiting another
page. **Open case workflow, logs and recordings** opens the exact graph snapshot
used for that case, including its goals, model and native environment.

## Workflows and native goals

Select supplied learned-model recipes, motion/zero/random baselines, or saved
policy workflows from the local run history. Recorded demonstrations are excluded.
Custom Python, model-process and LeRobot policies use the same workflow nodes;
they do not need a separate benchmark implementation.

Each policy workflow must contain one environment, one simulation and one Goal
node. The suite replaces the environment, Goal text, seeds and step budget for
each case. It keeps the remaining workflow, including model parameters and any
connected inspection or export nodes. Choose a policy-testing workflow when you
want evaluation without repeated dataset exports.

The supplied model recipes explicitly configure their required cameras and
state preprocessing. The suite preserves robot identity, native task and action
semantics. A compatible vector length alone does not make policies interchangeable.
Custom model processes must validate their actual observation/action contract.

An environment's native instruction supplies the default Goal. An explicit
environment `goal` in evaluation JSON can override policy language without changing
the native simulator task. Such trials retain the original native checker and
are labelled as having no independent custom-goal evaluator.

For context-based or counterfactual task rules, see
[the rule-evaluation guide](context-rule-evaluation.md). New semantics require
a matching task evaluator; an instruction override alone does not supply one.

## Results mean different things

The report keeps these separate:

- **Execution completed:** the software ran and recorded a trial. This does not
  assert that the robot accomplished the task.
- **Native task reached / not reached:** the simulator's own criterion. A
  trial may end early on native termination or continue to the step budget.
- **Unknown:** the native environment exposes no boolean outcome, an execution
  failed, or a scheduled outcome has not been recorded.
- **Evaluation scope:** a language-following policy, a baseline that ignores
  goals, or a custom instruction without an independent evaluator.

A policy's aggregate native success rate is shown only when every scheduled
trial has a known outcome without a trial error. Missing and failed trials are
never dropped to improve a percentage. Workflow errors, such as a later dataset
export failure, are counted separately from trial errors. A recorded native
outcome remains available even if a later workflow node fails.

Cases with execution errors retain their original error and job logs. Suggested
diagnostics recognize GPU memory, storage, graphics, policy timeouts, action
contracts, missing dependencies and checkpoint problems. These are hints based
on error/log text, not proof that a model lacks task-solving ability.

The specification, its SHA-256, concrete graphs, job IDs, attempts, trial outcomes,
native task metadata and source-summary hashes are retained locally under
`<workspace>/evaluations/<evaluation-id>/evaluation.json`. **Save evaluated
specification** exports the resolved graphs; **Save evaluation results** exports
the current results and provenance. No data is uploaded.

## Cancel, restart and resume

**Cancel evaluation** stops its active case and leaves remaining cases unstarted.
Other workflow jobs are not cancelled. An application restart marks an unfinished
evaluation as interrupted; it does not automatically start GPU work.

**Resume unfinished cases** retains already finished cases and starts the rest.
An interrupted or cancelled case receives a new job attempt; original job files
remain available. If a job finished just before shutdown, recovery reads that job
instead of submitting a duplicate. A job identity saved immediately before
submission also prevents duplicate submission after a restart.

The resumption unit is a policy/environment case, including its seeds. If that
case was interrupted midway through its seed list, resuming reruns that case's
seeds. Completed cases are retained. Use a new evaluation to change parameters or
repeat failed completed cases; this preserves the original evidence.

One suite can be active at a time per workspace. Its cases share the existing
workflow queue, so ordinary jobs and suites do not run simultaneous simulator
pipelines in that workbench. Separate applications or other GPU workloads are
outside this queue and can affect available memory and timing.

## Run the same evaluation from the CLI

From a source checkout, the supplied example selects three LIBERO Spatial tasks, three published policy
recipes and two seeds: 18 scheduled trials, each capped at 400 steps.

```sh
robogogogo-workbench evaluate examples/evaluations/libero-spatial.json --check
robogogogo-workbench evaluate examples/evaluations/libero-spatial.json \
  --server http://127.0.0.1:8765
```

For an installed app, use **Export evaluation JSON** in the GUI and substitute
that saved file for the checkout example path.

`--check` validates and resolves all pairings without creating a workspace,
installing runtimes or downloading checkpoints. To execute without a server:

```sh
robogogogo-workbench evaluate examples/evaluations/libero-spatial.json \
  --workspace runs/my-evaluation
```

To resume with the original or saved resolved specification:

```sh
robogogogo-workbench evaluate saved-evaluation.json \
  --server http://127.0.0.1:8765 --resume EVALUATION_ID
```

Resume rejects a specification with a different digest. Progress goes to stderr;
the final evaluation JSON goes to stdout. Exit status is 0 for validation or a
completed suite with all workflows executing successfully, 1 for execution errors
or cancellation/interruption, and 2 for invalid input/setup/submission errors.
Native task failure alone does not cause an execution-error exit status.

Evaluation JSON uses schema `robogogogo-evaluation-v1`. It contains `name`, `seeds`,
`steps`, `environments` and `policies`. Each environment has a unique `id` and
TaskConfig `parameters` (`preset` or `config`), with optional `goal`. Each policy
has a unique `id` and either a built-in `template` ID or an exported workflow
`graph`. Current limits are 16 environments, 16 policies, 32 seeds, and 512 trials
in total. See the [example](../examples/evaluations/libero-spatial.json).

These tools support reproducible integration checks and experiments. Small
numbers of tasks and seeds do not establish a reliable ranking or general-purpose
robot competence. See [the model guide](model-workflows.md) for each checkpoint's
declared adapter and the scope of native checks.

[0.13 validation](validation/workbench-0.13.json) records executed native trials,
software tests and browser checks.

## Retest a checkpoint from curated data

**Datasets → Test updated checkpoint** opens policy import with the selection's
training contract and environment. After import, **Compare original and updated
checkpoint** opens a resolved draft here. It uses fresh runs of both policies;
a bundled recording is replaced by an explicitly named zero-control baseline.
See [the complete data loop](policy-data-loop.md).

Retest links open a review of the resolved policies, tasks, goals, seeds and step
budget before execution. The original Hub revision is frozen; local checkpoint
fingerprints are checked again by workers. Changed or unversioned legacy local
checkpoints require restoring or rerunning the source snapshot.
