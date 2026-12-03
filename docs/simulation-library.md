# Robots and simulation assets

Open **Robots & assets** in the left sidebar. The library has
**101 configured manipulation scenes across 9 backend adapters and 27 asset groups**. The
**Simulators** page groups them by native engine/task framework and opens matching
workflows directly. It defaults to 90 robot-arm scenes; category filters also
expose hands and mobile manipulation. Locomotion, maze, Control Suite and drone
starters are absent from the active catalog. Advanced custom adapters retain
their own setup requirements.
[Native backend setup and verification](simulator-backends.md). Browse Scenes, Robots
or Assets, search by name, and filter by simulator, robot or asset. Thumbnails
are native camera observations captured at reset, rather than generated artwork.
Each scene card and the current robot panel provide **Choose compatible template**.
The picker recommends a setup using the selected environment's declared policy
adapters and shows the goal, behavior and setup requirements. It preserves the
robot, native task, objects and supplied goal. Policy-specific camera/state settings
are applied when required. Selecting a setup loads the canvas without starting a
run or downloading assets. **Reset & preview** prepares the simulator locally.

Native LIBERO scenes offer SmolVLA, π0.5 and, for Spatial, OpenVLA. SmolVLA is
recommended for its native adapter and smaller download; this is not a performance
ranking. Environments without a verified learned-policy recipe get a motion check
and random-control data collection. Their cards explicitly say these do not follow
language goals. The configured transfer profile exposes its experimental option
separately. **Use scene** remains available to change an existing setup directly.

![Choose a compatible template for the selected environment](images/environment-template-picker.png)

![Robot library with native simulation previews](images/robot-library.png)

The library includes fixed industrial arms, two-arm systems, a mobile manipulator
and lower-cost desktop arms. Native robot IDs remain in workflow JSON and
recordings; friendly names in the library group Panda across simulators.

| Robot | Starter tasks |
|---|---|
| UR5e | Lift, grocery placement, wiping, dual-arm lifting and peg insertion |
| Sawyer | Stacking, tool hanging, dual-arm lifting |
| IIWA | Opening a door, dual-arm peg insertion |
| Jaco | Square/round nut assembly |
| Kinova3 | Sorting milk, bread, cereal and a can into bins |
| Baxter | Two-arm hammer handover |
| xArm6 + Robotiq | Cube pickup and placement |
| SO100 | Cube pickup and placement |
| WidowX AI | Cube pickup and placement |
| Fetch | Mobile-manipulator cube pickup and placement |
| Franka Panda | LIBERO language tasks and scanned YCB object placement |
| PandaOmron | Cabinet, drawer, microwave and stove tasks in RoboCasa kitchens |

The native controller is part of each scene's contract. For example, the verified
UR5e wiping scene has six actions, Baxter handover has fourteen, SO100 has six,
WidowX AI has eight, and Fetch has thirteen. Shared vector dimensions alone do
not make policies interchangeable. Selecting a scene incompatible with the
provided OpenVLA adapter loads a **Motion check** workflow. It sends smooth,
bounded native controls so movement is visible, and explicitly ignores language.
The panel identifies the selected control and provides **Choose policy**.
**Zero actions** sends native zero commands; its effect depends on the controller. Existing saved zero-action
workflows retain their selection; **Try motion check** switches them with one
click. A compatible learned policy is needed to attempt a language goal.

**Panda Push** and **Panda Pick and place** include released CPU TQC policies
with native Panda-Gym numeric goals and full simulator state. Their matching
workflows are available through **Choose compatible template** and **Models**.
RGB is recorded for inspection. [Contract and qualification](trained-panda.md).

For LIBERO Spatial, **Use pretrained OpenVLA** builds the model/adapter workflow,
keeps your goal and task, and selects the required 256-pixel cameras. Selecting
the **LIBERO Spatial · OpenVLA** scene also loads that model workflow when the
current workflow uses a baseline. Other embodiments need their own compatible
Python or LeRobot policy; choosing a robot does not supply a trained model.

[Motion validation](validation/workbench-0.8.2.json) records paired zero/motion
runs across all 12 robot types and the completed default OpenVLA task. These
motion checks verify action execution and cameras; they do not solve the scene's
language task. RoboCasa setup checks completed asset-pack extraction receipts,
since the SDK's bundled directories contain only part of the required assets.

## Choose a scanned household object

Select **Panda · Scanned household objects**, or find a specific starter asset
such as the banana, mustard bottle, mug or drill in the Assets tab. Select the
**Robot & environment** node and use **YCB object** to choose among **74 supported
graspable objects**, or sample an object by seed. **Reset & preview** constructs
the actual selected collision geometry and shows its native RGB.

The upstream YCB pack contains 78 model definitions. ManiSkill excludes four
objects from this picking task; the workbench's choices follow that exclusion.
The package ships object identifiers and camera previews. The object meshes and
textures download on demand from the native ManiSkill source. The tested source
archive was approximately 25 MB, in addition to the simulator/runtime downloads.

Workflow JSON stores the selection on the task node:

```json
{"preset": "panda-ycb", "asset_ids": ["011_banana", "025_mug"]}
```

A subset samples among those objects using the episode seed. An empty list
restores sampling from all supported objects. The equivalent native TaskConfig
uses `kwargs.asset_ids`; the workbench implements selection before constructing
native scene geometry. This is an object-subset variant of `PickSingleYCB-v1`,
with its native goal and collision models. Episode metadata records the loaded
object ID, requested subset, native task variant and source. The policy's task
instruction names the object that was actually loaded. Object poses remain
excluded from policy state.

## More than tabletop blocks

Household scenes include milk, bread, cereal, cans and sorting bins. Assembly
scenes use nuts, pegs, a frame and a hanging tool. Articulated scenes expose a
door/handle, cabinet, drawer, microwave and stove controls. LIBERO supplies its
native tableware and object arrangements; RoboCasa supplies kitchen fixtures,
materials and layouts. The Assets tab shows each group's source and download
requirements and links to compatible scenes.

Required assets are discovered in the native runtime. ManiSkill preparation
includes both the robot and the task's registered asset dependencies, so YCB
scenes download the YCB pack automatically. RoboCasa's kitchen packs are larger
and can occupy several GB. Completed downloads are reused. New simulator
runtimes, packages and downloads are kept in the workbench workspace; launching
from a checkout installs that checkout into managed runtimes.

MuJoCo scenes require a working graphics renderer. ManiSkill RGB requires an
existing compatible NVIDIA driver and Vulkan renderer; physics in these presets
uses the CPU. The app installs local Python packages and does not install system
drivers. See [installation details](integrations.md).

## Verification and sources

The original 30 presets were reset and stepped for three actions with native backends;
29 produced camera observations and the Pendulum diagnostic is state-only.
Recordings were validated and camera previews generated from those recordings.
A separate YCB check confirmed selected geometry, instruction/provenance and
repeatable state/RGB at the same seed. These short zero-control runs verify
integration; they do not demonstrate task-solving performance.
The additional Panda transfer preset was reset and ran a fresh 220-step SmolVLA
episode with both native cameras. That transfer attempt did not solve Lift; see
the [model workflow guide](model-workflows.md).
[Executed validation](validation/workbench-0.7.json).

Physics, robot descriptions and asset rights remain with their upstream sources:
[robosuite robots](https://robosuite.ai/docs/modules/robots.html),
[robosuite objects](https://robosuite.ai/docs/modules/objects.html),
[ManiSkill](https://github.com/haosulab/ManiSkill),
[YCB](https://www.ycbbenchmarks.com/), and
[RoboCasa](https://robocasa.ai/). The library does not relicense third-party meshes,
textures or benchmark assets.

[Environment picker and template execution checks](validation/environment-templates.json)
cover all 31 recommendation configurations and fresh execution of the nine shipped templates.
