# Context, task rules and native outcomes

RoboGoGoGo executes compatible policies and records what happened in native
simulation. A changed instruction, a successful workflow and a correct task
outcome are different observations. Use the [Panda Lift reference](reference-experiment.md)
for the complete current training-to-execution path, and
[evaluation suites](evaluation-suites.md) for matched checkpoint comparisons.

## What works today

| Capability | Current scope |
|---|---|
| Fixed native checkpoint | Runs only with its declared robot, controller, sensors and processor. Lift BC does not interpret language. |
| Goal override in a suite | Changes policy language; the native task checker remains in place. The report labels custom goals without an independent evaluator. |
| Optional ColorReach example | Two known instructions with a matching evaluator; not inference of new rules from video. |
| Custom/model-process adapter | A route for custom inference, with contract validation; dependency isolation alone is not a benchmark privacy boundary. |
| Native outcomes and recordings | Inspect success, unknown results, errors, camera/state/action traces and the exact evaluated workflow. |

Typing “use another bin mapping” does not redefine robosuite PickPlace. A policy
following that text might satisfy the new instruction while failing the original
native task, or pass the native task while ignoring the text. Neither outcome
alone measures arbitrary rule following.

## Proposed context-rule evaluation

The [ICLWorld paper/code review](https://github.com/RoboGoGoGo/robogogogo-papers/tree/main/research/robot-rsi/iclworld-2026-12-02) motivates a separate research
harness with matched text/video/no-context conditions, rule versions and
independent evaluation. This is a proposal, not a built-in benchmark or a new UI
feature. Existing native grocery-sorting scores retain their current meaning.

Start with one new task wrapper whose evaluator checks an explicitly assigned
object-to-destination rule. Keep public policy inputs separate from private rule
and scoring data, including fields in serialized environment metadata. The
workbench is an operator tool: an agent able to inspect its files or backend APIs
must not be assumed isolated from evaluator data.

Record three independent results: rule-question correctness, native complete-task
success, and execution status. A faithful pre-action context fork can diagnose
understanding without feeding the question or answer back to execution. A
standalone video question is useful but has a different provenance label.

For a native adaptation, count simulation steps, high-level commands and elapsed
time separately. ICLWorld's GUI action budget cannot be copied as an equivalent
20 Hz step limit. Evaluate fresh matched scenes, retain all failed and unknown
trials, and report coverage as well as success.

RoboGoGoGo owns execution/replay and native outcomes; RoboPolicy owns training
and releases; RoboAgent may coordinate interpretation and bounded improvement.
Future context transport and rule-specific evaluation need versioned contracts
and tests in their owning modules. Reuse the [shared data standard](data-standard.md)
instead of treating a research example as a supported artifact schema.
