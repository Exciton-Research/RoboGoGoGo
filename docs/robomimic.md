# Native robomimic models and environments

robogogogo v0.18.0 adds a native robomimic environment adapter and an isolated
runtime. It uses the original robot/controller and policy-observation definition
instead of inferring compatibility from action dimensions.

In [robopolicy](https://github.com/Exciton-Research/robopolicy), train on a public
robomimic dataset or import a native checkpoint trained elsewhere, then export
its workflow. Import that JSON with the graph toolbar's **Import workflow JSON**
button. The workbench installs its local robomimic runtime when needed. The model
continues to run in its own environment via the existing process-policy interface.

The Gymnasium ID is
`robogogogo.environments.robomimic:RoboGoGoGoRobomimic-v0`. Its JSON definition
contains native environment/controller metadata, state shapes, camera names,
runtime versions and instruction. The constructor verifies the definition hash
and native versions. It does not load a model checkpoint. Native task success
comes from `env.is_success()['task']`, with a default 400-step cap.

The robot list and control fields come from metadata; the adapter is not limited
to Panda. The first physically tested pairing is the public Lift/Panda task and
a BC-RNN state policy. That policy uses privileged object state and does not
interpret language. Editing the Goal cannot give it a different learned task.
Additional task/robot pairings require validation. Depth/scan observations are
unsupported; RGB serialization has unit coverage, while this first measured
policy uses low-dimensional state.

Runtime pins: robomimic v0.5.0, robosuite 1.5.1 and MuJoCo 3.3.7. The installer
provides a local CMake 3.x and CPU PyTorch; a native compiler/make toolchain is
required for the upstream EGL probe. Model training uses a separate optional
environment. Workflow paths refer to local artifacts and interpreters, so export
again after moving them. The upstream model/data retain their own licenses.
