# Physics-aware interaction learning

RoboGoGoGo 0.23 executes native dynamics, exposes physical feedback and evaluates
changed physical conditions. RoboPolicy 0.10 learns SAC policies or a TD-MPC2
latent world model and planner. The shared SDK 0.9 defines the physical settings
and policy interface. No demonstration dataset is required. Native rewards remain
supervision; these are privileged-state reinforcement-learning methods.

## Use the workbench

Open **Models → Learn through interaction**, choose a native robot-arm task and
select **SAC** or **TD-MPC2**. TD-MPC2 currently uses one Linux/Python 3.12 CPU
worker and native robosuite state tasks. Its separate runtime adds TensorDict
0.8.3 to the pinned online runtime. Other simulator integrations retain their
existing execution support.

For PickPlace tasks, **Use contact, velocity and grasp observations** adds physical
features. **Vary object mass and sliding friction** samples mass scales from
0.5–2 and sliding-friction scales from 0.5–1.5 at reset. The default conditions
remain nominal. These settings are preserved in the request and exported release.
Training uses state, without camera encoding at every step.

Monitor native evaluation outcomes alongside loss and physical feedback. Stop
saves a complete checkpoint; resume starts a new run and new simulator episodes
while restoring learning state. A completed job exports its exact inference
release. **Open learned policy** and **Run learned policy** use that release.
Live views and recordings show contact force, active/stable grasps and native
bin placement; seeking restores the feedback for that recorded transition.

**Evaluate physical changes** opens Compare with three fixed cases and three
fresh seeds (300000–300002): nominal, 3× task-object mass, and 0.25× sliding
friction. It retains the learned model/runtime binding and the native task's
success criterion. Trials are headless, with state/action/diagnostic recordings.
Physical-condition variation does not change the observation/action interface;
adding physical observations does change it. Old state policies retain their
original interface and are evaluated with physical diagnostics only.

## Physical settings and observations

Use this in a native PickPlace TaskConfig's `kwargs`:

```json
{
  "physics": {
    "observations": true,
    "mass_scale": [0.5, 2.0],
    "friction_scale": [0.5, 1.5]
  }
}
```

Scales accept a scalar or an ordered inclusive range within 0.25–4. Reset uses a
separate seeded physical-condition generator. Each task object's mass is sampled
independently; one sliding-friction scale applies to the scene. Original arrays
are restored at each reset before scaling, so changes do not accumulate.
Task-object body mass and inertia scale together at fixed geometry. All geom
sliding coefficients and both explicit-pair sliding coefficients scale, including
table/gripper materials, because MuJoCo contact mixing can otherwise mask an
object-only change. Torsional/rolling friction stays native. Mass-derived constants
are refreshed before the native reset. This is controlled dynamics variation,
not a claim that new masses or friction have been identified from observations.

`pick-place-contact-v1` appends 18 fields per native object in its declared order:

| Fields | Units / meaning |
|---|---|
| `linear_velocity.xyz`, `angular_velocity.xyz` | World-frame root velocity, m/s and rad/s |
| `goal_delta.xyz` | Root-to-bin-center displacement in m, with nominal upright resting root height |
| `gripper_distance` | Gripper-site to object-root distance, m |
| `gripper_normal_force`, `gripper_tangential_force` | Sums of contact-force magnitudes, N |
| `gripper_contact_count` | Object-to-gripper native contact count |
| `grasped`, `stable_grasp` | Native bilateral grasp; stability proxy adds relative motion thresholds |
| `height_gain` | Root height above episode reset, m |
| `placed` | Native object's bin condition |
| `slip_speed` | Root motion relative to the gripper's rigid-body motion, m/s |

The full four-object grocery task adds 72 values named `physics.<object>.<field>`.
The descriptor records layout, units, frame and provenance. Masses, inertias and
friction values are hidden from the policy vector; realized values remain in
experiment metadata. Stability requires native bilateral contact, relative
linear speed below 0.05 m/s and angular speed below 1 rad/s. Slip compensates
gripper rotation about its site. These are simulator-derived proxies, not tactile
measurements. Forces are sampled at control boundaries, not continuous peak net
wrenches. A grasp loss can be an intentional release. Native bin proximity is not
an additional released-and-settled criterion. Native success is reported separately.

## Data and storage

| Artifact | Contents and location |
|---|---|
| TaskConfig | Physical settings under `kwargs.physics`; mass/friction conditions excluded from interface hashing |
| EnvironmentSpec | `task_metadata.physics`: schema `robogogogo-physics-v1`, descriptor, realized reset parameters; `state_names` declares selected inputs |
| StepResult / episode | `diagnostics.physics`: bounded numeric values, events, stage rewards, force and placement counts, aligned with each transition |
| Learning run | `W/learning/<id>/work/`: request, per-episode physical summaries, metrics, evaluations and checkpoints |
| Model release | `W/models/local/online-<id>/0.1.0/`: safetensors, JSON configuration/binding and exact-checkpoint evidence |
| Runtime | `W/environments/online-rl-sac292-torch213-physics1/` or `online-model-based-tdmpc2-332f19e-cpu1/` |

The environment-definition probe describes one reset; per-episode logs/evaluation
rows carry actual sampled conditions for that episode. Recordings keep the named
layout in environment metadata and compact values at each transition. Diagnostics
remain bounded to 32 MiB per episode. Weights, replay, environments and recordings
stay local and outside Git. Cloud storage can use the same logical contracts with
its own database/object-store/job metadata.

## Learning implementation and limits

TD-MPC2 uses the official [upstream](https://github.com/nicklashansen/tdmpc2/tree/332f19e4aba4bffe2dc736f45ea7f7bdc585903a)
learning core at `332f19e4aba4bffe2dc736f45ea7f7bdc585903a`, with its MIT license
and source inventory retained. The qualified port uses the upstream 1M state-model
architecture, CPU execution and bounded planner settings. It learns latent
transition, reward, value and policy functions, then plans through that learned
model. It is not a differentiable MuJoCo model, a hard physics constraint or an
upstream benchmark reproduction. No upstream task catalog is imported.

RoboPolicy owns whole-episode replay, optimization, recovery and portable export.
RoboGoGoGo owns native simulation and planner inference. Inference loads verified
safetensors and JSON without importing RoboPolicy; replay/optimizers stay in the
training checkpoint. The consumer reconstructs TensorDict architecture metadata
locally and checks the exact tensor inventory.

Native tests cover nominal-dynamics parity, repeatable mass/inertia/friction
changes, recording alignment, real model updates, checkpoint resume and exported
planner parity. Task competence still needs adequate training and independent,
multi-seed evaluation. Contact features and a world model alone do not establish
better control, cross-robot transfer or RSI.

[Learning/experiment guide](https://github.com/RoboGoGoGo/RoboPolicy/blob/main/docs/physics-learning.md)
· [Data standard](data-standard.md) · [Online learning](online-learning.md).

[Native, browser and independent-consumer qualification](validation/physics-learning-0.23.json).

The retained 4000-interaction comparison completed all three variants and
27 fresh-condition trials, with zero native sorting successes and no acquired
grasps. The exact checkpoints appear under Models → Trained locally as
`pickplace-sac-state-pilot`, `pickplace-sac-physics-pilot` and
`pickplace-tdmpc2-physics-pilot`. [Outcomes and limits](https://github.com/RoboGoGoGo/RoboPolicy/blob/main/docs/physics-learning.md#retained-4000-interaction-pilot).
