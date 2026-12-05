# Generated experience across the three packages

RoboScenario runs scripted or upstream motion-planning teachers through native
simulation. RoboPolicy learns from the resulting experience. RoboGoGoGo executes
policies and inspects independently recorded outcomes. The packages share data;
they do not share ownership of simulation, learning and generation code.

## Browser transfer

1. In RoboScenario, finish a generation run and choose **Export dataset ZIP**.
2. In RoboGoGoGo, open **Datasets → Import generated experience**, select that ZIP
   and choose **Import dataset**.
3. Inspect the original RGB cameras, state/action alignment and native outcomes.
   Training/validation counts, successful episodes and failures are shown together.
4. An eligible import provides a RoboPolicy GoalBC baseline command. Run it in an
   environment with RoboPolicy and its simulation extra installed. Evaluate the
   checkpoint with `evaluate-native`, then export its native workflow with
   `export-workflow --dataset ...` for execution in RoboGoGoGo.

Import copies the recordings into the receiving workspace's `datasets/<id>/`.
It does not require the generator checkout or RoboPolicy. The original source is
preserved. Imports retain their own identity and survive server restarts.
Generating demonstrations, optimizing a loss and achieving a held-out task
success are separate results; the UI does not turn teacher success into a
learned-policy score.

## Existing formats, one shared contract

The transfer ZIP is a container for the existing `robopolicy-dataset-v1`
`dataset.json`, its indexed `robogogogo-workbench-episode-v1` ZIP recordings, and
`scenario.json` when source provenance is pinned. It is not a new trajectory
format. Every episode keeps T actions, T+1 observations, native controller bounds,
control rate, camera streams, seed, instruction, teacher identity and outcome.

The SDK owns lightweight canonical observation/action fingerprints and dataset
metadata validation. Existing RoboPolicy fingerprints remain compatible. Core
verifies archive hashes, episode contents, actual outcomes, seeds, instructions
and matching contracts. Train/validation layout seeds must be disjoint. Changed
or forged recordings fail verification; imports never execute uploaded code.
Transfers are bounded to 2 GB and 260 inventoried files. Larger corpora should use
native dataset storage rather than this local browser transfer path.

## Native ManiSkill teachers

`ManiSkillTeacherView` lets installed upstream teachers use their native Gym
interface while each action passes through the same Core validation, physics step
and recording callback. The teacher's reset reuses the recorded initial state;
a second reset or a different seed is rejected. Native robot proprioception is
kept separate from privileged scene state used by the teacher. RoboScenario owns
teacher selection and bounded execution; Core supplies the execution bridge.

RoboScenario qualifies its planner in a separate NumPy/SciPy-pinned runtime.
Ordinary ManiSkill execution in RoboGoGoGo does not require MPlib or a teacher.
