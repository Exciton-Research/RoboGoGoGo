# Train a policy with robopolicy

[robopolicy](https://github.com/Exciton-Research/robopolicy) is the separate
learning repository. robogogogo owns environments, recording, evaluation and
the workbench; model training, processors and checkpoints belong in robopolicy.

The first integration uses the Gymnasium environment
`robogogogo.environments.color_reach:RoboGoGoGoColorReach-v0` (v0.17.0+).
It is a procedural MuJoCo two-joint arm reaching above a red or blue cube.
No robot assets are downloaded. It is a bounded reference experiment, not a
general-purpose VLA or grasping benchmark.

Observations are 64×64 RGB and six robot measurements; actions are two normalized
world-XY end-effector deltas, scaled to 0.03 metres per 20 Hz command. Native
inverse kinematics drives MuJoCo position actuators. Object poses are available
only to the teacher/evaluator.

Recognized goals: **Reach above the red cube.** / **Reach above the blue cube.**
Changing the goal changes the predicate without changing the seeded initial
scene or observations. Staying within 0.04 m in XY for three steps succeeds;
reaching the other cube ends as failure. Arbitrary user text has no invented
evaluator. This checkpoint rejects text outside its supported set.

In the robopolicy checkout, follow its collect/train/evaluate commands, then
`make workflow`. Import that JSON using **Import workflow JSON** in the workbench
toolbar. Normal live viewing, progress, recording and episode inspection apply.
The isolated model process uses robopolicy's interpreter and checks its training
contract before prediction. Export again after moving the files.

Report results using paired initial layouts and fixed/swapped instruction
controls. robopolicy documents the measured recipe and scope. Success here
does not establish pretrained VLA capability on unrelated tasks or robots.
