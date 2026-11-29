# Run a VLA with a robot and environment

The workbench shows the native robot camera beside the node graph. A workflow
connects **Robot & environment → Robot action adapter → Run simulation**, with
**Load VLA model** supplying the adapter. The model runs locally in a separate
Python environment. Camera playback, actions, task outcomes, portable recordings,
and dataset export use the same workflow system.

## Try the robot immediately

Start `./robogogogo` from a checkout, or install the Python package and run `robogogogo`.
Open `http://127.0.0.1:8765/workbench/`.

Open **Workflows** in the left sidebar. Choose **Watch a real pretrained VLA rollout**, then **Run workflow** and
**Play recording**. This bundled example contains actual OpenVLA-controlled
LIBERO simulation: RGB from the scene and wrist cameras, robot state, native
actions and task feedback. Scrub to frame 86 to see the recorded task goal.
Playback requires neither a simulator nor model weights nor a GPU. It is a
recorded example, labelled as such in the scene.

Choose **Run pretrained OpenVLA locally** to create a new simulation. **Reset &
preview** installs the simulator if needed and shows a fresh native reset
observation without downloading the model. **Run workflow** also installs the
model runtime, downloads the checkpoint, and lets the policy control the robot.
During inference the camera updates in the scene; after completion, replay and
inspect the recorded episode. Settings and workflow templates are in the left sidebar, the node graph is in
the center, and the robot camera and playback controls are in the right panel.
Select a node to edit its settings on the left.

![Native robot scene and VLA workflow](images/vla-workbench.png)

On this server, the provided recipe was checked on an NVIDIA RTX A6000. The first
model download is approximately **15 GB**; allow at least **20 GB free VRAM**
for CUDA inference, plus space for Python runtimes, simulator assets and runs.
The runtime uses BF16 and CUDA 12.6 PyTorch with the existing NVIDIA driver.
CPU inference is selectable, uses float32, and needs substantially more RAM and
time. CPU model inference and macOS model inference have not been validated in
this release. Native CUDA inference is supported on Linux; Windows uses WSL2.
The app installs packages locally and does not install system drivers.

## What the supplied model actually supports

The first supplied recipe uses the published
[OpenVLA 7B LIBERO Spatial checkpoint](https://huggingface.co/openvla/openvla-7b-finetuned-libero-spatial)
with LIBERO Spatial, its native Panda robot, 256×256 cameras, 20 Hz delta
OSC_POSE controls, and seven action dimensions. The workbench itself also
supports other robots and backends; this checkpoint's adapter is specific to
its training contract.

The conversion follows the upstream
[LIBERO evaluator](https://github.com/openvla/openvla/blob/main/experiments/robot/libero/run_libero_eval.py):

- Convert the standardized scene camera to the reference orientation, then use
  the reference JPEG/Lanczos resize and 0.9-area center crop.
- Build OpenVLA's language prompt and denormalize actions with `libero_spatial`
  statistics from the checkpoint.
- Preserve six native motion controls; rescale, binarize and invert the gripper
  command to LIBERO's convention. Validate native action bounds.
- Settle the environment for ten steps with the reference open-gripper action
  before the first model observation.

Incompatible cameras, robot, controller, task suite and action dimensions are
rejected. The adapter does not invent a mapping between unrelated embodiments.
The **Goal** node supplies your policy instruction to the **Robot action adapter**.
Every starter workflow includes a prefilled Goal. Edit it directly in its card
or in **Your goal** on the left. Any nonempty goal can be tried; the example
instruction does not restrict your text. LIBERO's native success check still
evaluates its original task; both instructions are retained in the recording.
See the [Goal-node guide](goal-nodes.md).

The curated weights revision is
`962318cec55ac10993ff0f5f43eda9a270b4c873`. Inference implementation comes from
`openvla/openvla-7b` revision
`47a0ec7fc4ec123775a391911046cf33cf9ed83f`, independently pinned from the weights.
The model's published license is MIT. Weights are downloaded on demand and are
not included in the package.

## Your Hugging Face model or local checkpoint

Select **Load VLA model**. Keep the supplied recipe, enter an alternative
Hugging Face repository/revision, or provide a local checkpoint directory. The
current loader accepts **OpenVLA checkpoints compatible with LIBERO Spatial**,
including the required action normalization statistics. Hugging Face revisions
are resolved to immutable commits; local checkpoints have their own provenance
and are not labelled as the curated published checkpoint. Safetensors and
configuration/tokenizer data are loaded; model implementation stays pinned to
the reviewed base implementation instead of executing code from an arbitrary
checkpoint repository. Parameter compatibility is checked during loading.

Other VLA architectures need their matching processor and robot/action adapter.
Use **Robot policy → LeRobot checkpoint** for a checkpoint supported by the
installed LeRobot SDK and a matching exported dataset contract, or **My Python
policy** for your own implementation. The [policy protocol](platform.md) covers
isolated process inference and custom policies. Importing any Hugging Face model
ID is not a universal robot conversion.

To change the LIBERO task while retaining this model pairing, select **Robot &
environment → Custom TaskConfig JSON**, keep the supplied camera/controller
contract, and change `task` to another `libero_spatial/<index>` value. Other
robot presets can be tested with their own compatible policies. The environment
menu remains independent of the model loader; validation explains mismatches.

## Local files and reproducibility

Workspace `models/` contains downloaded checkpoints and download metadata;
`jobs/<id>/model/model.json` records the source revision and checkpoint identity.
The exact graph is saved in `jobs/<id>/job.json`. Episodes contain native
controller/camera metadata, policy provenance, observations and actions.
Runtime logs, including model installation and inference errors, appear in
**Run log**. Recorded PNG frames remain lossless; the live scene uses lighter
JPEG previews. No model inference service or dataset upload is required.

The bundled example reached native success at 86 actions on task 0, initial
state/seed 0. The measured run took 81.89 seconds including model loading, with
4.3 seconds of simulated action time. This is **one task trial**, provided to
verify a complete local model-to-robot path. It is not an estimate of benchmark
success rate or evidence that other tasks, seeds or embodiments will succeed.
[Executed checks and provenance](validation/workbench-0.6.json).
