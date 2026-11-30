# Run the trained ToolHang policy

Choose **Templates → Run learned policies → Run Diffusion Policy · ToolHang
locally**, then **Run workflow**. The first run installs a private runtime and
downloads the 144 MB publisher checkpoint. The interface includes native camera
updates, progress, logs, recordings and the normal report/export path.

This example uses **Panda**, **robosuite 1.4.1**, a 20 Hz absolute EEF controller
and a trained Diffusion Policy. CPU inference is supported; rendering still needs
working MuJoCo graphics. The managed runtime does not replace the main robosuite
runtime, change drivers or modify the system Python installation.

The existing **Sawyer · Hang a tool** scene has no packaged task-solving policy.
Its motion starter tests controls and recording. In **Choose compatible template**,
**Switch to Panda trained example** explicitly selects this different, supported
robot/controller pairing. A Panda checkpoint is not automatically applied to
Sawyer. **Robots & assets → Policy support** lets you filter for scenes with
packaged trained recipes; adapter availability does not guarantee task success.

## What the policy uses

This is a single-task state policy. Its 53 input values include object poses,
relative poses, assembly flags, EEF pose and gripper state. These are privileged
simulator observations, including the native frame-assembly and tool-on-frame
predicates. They are declared in the contract and saved in recordings. This is
not a camera-only VLA evaluation, and the policy does not interpret goal text.

The checkpoint emits absolute XYZ, 6D rotation and gripper targets. The adapter
converts rotation to native axis-angle while preserving the checkpoint's float32
rotation arithmetic. Position and rotation targets are never clipped as though
they were normalized delta commands. The pinned robot, simulator version, state
ordering and controller semantics are checked before inference.

## Steps and outcomes

New simulations still default to **400 steps**. This starter uses publisher test
seed **100001**, which completed the local integration trial within that cap.
This is a selected working example, not a claim about all initial states.

The publisher used a **700-step** evaluation budget. Other tested initial states
needed more than 400 steps. The canvas displays the difference and provides
**Use 700 steps** as an explicit choice. It does not silently increase your budget.
Changing the seed, runtime, precision or physics can change contact-rich outcomes.
Inspect the recording and native task feedback for each fresh run.

The Goal node preserves the experiment's instruction. Editing it does not retrain
this controller, create another assembly task or make the policy follow language.
Use a policy trained for the behavior and robot you want to test.

## Sources and packaging

The implementation uses the publisher's
[Diffusion Policy code](https://github.com/real-stanford/diffusion_policy) at
`5ba07ac6661db573af695b419a7947ecb704690f` and the
[ToolHang low-dimensional Transformer checkpoint](https://diffusion-policy.cs.columbia.edu/data/experiments/low_dim/tool_hang_ph/diffusion_policy_transformer/train_0/checkpoints/).
The source checkpoint SHA-256 is
`a0ebb5aec0da31c5f2f18be326e73275460e17c855b9a6bc1ad264c929922fff`.
The source model is loaded only after that checksum passes, using PyTorch's
restricted loader with the required configuration types. EMA tensor weights are
converted locally to safetensors. No checkpoint weights are distributed here.

The pinned upstream setup file omits namespace packages from ordinary wheels.
Managed setup builds a local wheel with namespace-package discovery; inference
source remains unchanged. The source revision and runtime package inventory are
retained locally, and installation import checks verify the policy module.
Git is needed for this optional runtime's source dependency. The source code is
MIT-licensed; downloaded weights and benchmark assets retain their publisher's
terms. robogogogo's license does not relicense them.
