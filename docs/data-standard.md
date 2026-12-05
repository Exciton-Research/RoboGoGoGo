# Shared robotics data standard v1

RoboGoGoGo and RoboPolicy exchange versioned artifacts through the independent
`robogogogo-sdk`. RoboGoGoGo owns execution and observation; RoboPolicy owns
learning. Each can be used without installing the other application. Local,
remote and hosted installations retain the same content identities and meanings.

This is the cross-project ownership and compatibility standard, version **1.0.0**.
It maps existing payloads; it does not introduce a replacement dataset encoding,
robot protocol or package kind. [Formats and storage](data-formats.md) gives exact
files, locations and import commands. SDK `data_formats()`, `robopolicy formats`,
`robogogogo package formats` and `GET /api/workbench/formats` expose the same
machine-readable ownership catalog. Producer/consumer lists describe the reference
implementations; third-party tools can implement the same contracts.

## Component boundaries

| Component | Owns | Exchanges | Boundary |
|---|---|---|---|
| Shared SDK | Package/entry schemas, immutable references, inventories, dependency verification and format catalog | Verified content and exact dependency identities | Imports no simulator, application, model framework or cloud service |
| RoboGoGoGo | Environment adapters, native execution, recording, playback, dataset export and simulation evaluations | Environment specifications, episodes, exported datasets, execution results | Does not implement model optimization or treat a training run as an executable release |
| RoboPolicy | Training recipes, dataset provenance, splits, processors, training/resume state, releases and checkpoint-bound evidence | Native datasets/checkpoints and portable inference releases/packages | Training can run independently of the workbench or a simulator |
| Native frameworks | LeRobot/robomimic dataset and checkpoint encodings | Native files and native configuration | Conversion retains their declared semantics and original provenance |
| Cloud service | Authorization, DB lifecycle, object locations, cache and queue dispatch | The same shared content/reference identities | Infrastructure metadata stays outside portable payloads |

The SDK currently lives at `packages/robogogogo-sdk` in the RoboGoGoGo repository
and is independently installable. Its dependency graph stays small: JSON Schema
validation, standard-library code and data files. Repository location does not
make the simulation application a dependency of RoboPolicy or hosted storage.

## Domain models and authorities

| Domain | Authority and existing representation | Required meaning |
|---|---|---|
| Robot/body, scene, task and sensors | Environment package `entry.json` → `presets[].config`; native adapter publishes `EnvironmentSpec` | Robot identities, task/instruction, native backend, runtime version, sensor layout and control configuration |
| Observation/action contract | `EnvironmentSpec` and exported `robogogogo.json.dataset_contract` | Ordered state/action names, action bounds and semantics, named cameras and control rate |
| Episode | RoboGoGoGo episode ZIP and `trajectory.npz` | T actions/transitions and T+1 aligned observations; reward, termination, truncation and known/unknown success |
| Training dataset | Native LeRobot or robomimic files; source manifest and exported contract alongside them | Immutable source/revision, hashes, license, episode splits and observation/action meaning |
| Training run/checkpoint | RoboPolicy request/run records and framework-native resume state | Recipe/code/dataset identity, seed/device, processors, optimizer/scheduler/RNG state where supported |
| Inference model release | `robopolicy-model-release-v1` | Exact inference inventory, native model format, processors, compatibility binding, provenance and checkpoint-bound evidence |
| Policy component | SDK policy entry with a descriptor or curated recipe | How an installed adapter loads and invokes compatible inference weights |
| Workflow/pipeline/settings | SDK kind-specific entry contracts and exact package dependencies | Execution composition and defaults, without publisher machine paths |
| Evaluation evidence | Release `robopolicy-results-v1`; separate workspace suite `robogogogo-evaluation-v1` | Evaluated checkpoint, environment, task, seeds, horizon, evaluator and native outcomes |
| Shared identities | SDK `PackageReference {id, version, sha256}` and `BlobReference {sha256, bytes}` | Immutable content, independent of where it is stored |

There remain exactly five package kinds: environment, policy, pipeline, workflow
and settings. A robot mesh, URDF, calibration or task asset can be inventoried
inside a supported environment package. A dataset or model release retains its
own format; wrapping its files in a ZIP does not create a new package kind or
install an executable adapter.

## Composable scenario definitions

SDK 0.11 adds portable component definitions for environments, robots, sensor rigs,
assets, tasks, skills, programs, native bindings and scenario templates. Exact
`{kind,id,version,sha256}` references compose these models into a scenario;
`roboscenario-generation-v1` adds seeds, splits and recording/execution limits.
The resolution lock retains selected component identities, provider implementation
inventories and schema identity. Source definitions belong in version control;
large resource bytes are referenced by hashes and may live in local caches or
object storage. DB, cache and queue records remain deployment concerns.

These are domain models inside existing content packages, not new package kinds.
The SDK validates their structure and portable integrity without applications or
simulators. RoboScenario's installed providers declare and validate actual
execution pairings. A task can declare native physical end conditions separately
from a skill program. Existing recipes remain readable and retain their native
observation/action fingerprints through compatibility bindings. Core dataset
inspection verifies and exposes a saved resolution lock without loading its
producer plugin; RoboPolicy can do the same while loading generated data.

## Compatibility before control or training

A consumer checks five separate gates:

1. **Schema and version:** recognize the artifact kind and its supported schema.
2. **Content identity:** verify the original manifest, every inventoried file,
   dependency closure and lock. Preserve original manifest bytes.
3. **Runtime and adapter:** identify an installed compatible loader/environment
   adapter and supported runtime versions. A valid manifest alone proves structure.
4. **Robot and observation/action semantics:** match the required robot/controller,
   ordered features, bounds, units, reference frames, camera conventions,
   calibration where required, normalization and control frequency.
5. **Evidence identity and protocol:** bind any reported outcome to the actual
   checkpoint, environment/task, reset seeds, step cap and evaluator.

Structural gates are implemented by SDK validators; native semantic gates are
implemented by each supported adapter and training recipe. There is no generic
proof that any two robot contracts are interchangeable. Missing or unsupported
bindings must remain explicitly unpaired until that adapter is implemented and
verified. Inspection/download may succeed for an unpaired model; execution cannot
be inferred from that inspection.

For example, Panda and xArm policies can both produce seven numbers while those
numbers refer to different controls. Relabeling them or copying a successful score
cannot establish transfer. A verified adapter or newly trained policy must supply
the target contract. Changing camera placement, calibration, controller or body
requires a new contract/binding identity and fresh evidence for the changed setup;
unchanged weights retain their original identity.

At the runtime boundary, RGB observations are HWC uint8 with declared camera
names/shapes. Dataset exporters may use another native layout, such as CHW, but
must retain the mapping and current/next alignment. State-only tasks declare no
RGB cameras. Evaluator-only object poses, task success and privileged diagnostics
remain separate from policy observations unless the policy explicitly declares
those inputs. Unknown success stays unknown; workflow completion, reward, replay
and imported evidence do not create an independent successful task trial.

## Portable content and execution state

The catalog classifies artifacts as:

- `portable-content`: complete inventories/dependencies can move unchanged;
  execution still passes the compatibility gates.
- `native-artifact`: native files travel with their framework/version and semantic
  contract. Dataset roots or resume configuration may need explicit rebinding.
- `host-bound`: local paths, job state or workspace references must be regenerated
  at the destination. These are useful operational records, not exchange bundles.

A portable package uses `package://self/...` or a declared dependency reference.
The consumer resolves locations when materializing the graph. A local process
workflow with `/home/.../python` and checkpoint paths remains host-bound. Export a
verified release/package for exchange; regenerate local execution paths on import.

Inference releases contain selected weights/processors, binding and evidence.
They do not carry a resumable optimizer by implication. Resuming training and
fine-tuning from inference weights are different operations with separate records.

## Same content in different environments

| Execution/storage environment | Where content lives | What may change | What remains unchanged |
|---|---|---|---|
| Local workstation | Authored directories; installed workspace package objects/bundles; native datasets/runs | Workspace root, virtualenv and materialized paths | Original manifests, file hashes, dependency identities and robot semantics |
| Another machine or remote GPU host | Transfer a verified bundle/release, install dependencies, materialize local paths | Interpreter, cache, device selection within supported runtime contracts | Dataset splits, checkpoint identity and recorded evaluation provenance |
| Hosted service | Immutable original bytes in object storage; authorized DB records reference them | Bucket/key, DB IDs, cache entries and dispatch attempts | Portable package/reference shapes and payload bytes |
| Another simulator or physical robot | Target adapter implements the declared contract | Backend implementation, device I/O and target binding | Explicit meanings of observations/actions; target performance requires fresh evaluation |

The last row is an adapter requirement and research direction, not a claim that
all simulators, physical robots or distributed workers are already supported.
Cloud provider deployment also remains separate work; current cloud tests cover
contract projections and fixture transports.

Cloud responsibilities are precise: DB records own authorization and durable
lifecycle; S3/R2 stores verified payload bytes; caches hold rebuildable copies;
queues carry lookup/dispatch pointers. A signed URL is temporary access, a queue
message is delivery state, and a SQL JSON projection is an index. None replaces
an immutable artifact. Hosted deployment is outside the public application
implementation described here.

## End-to-end exchange

```mermaid
flowchart LR
  G[RoboGoGoGo: execute and record] --> D[Native dataset + contract + provenance]
  D --> P[RoboPolicy: train and evaluate]
  P --> R[Inference release + evidence]
  R --> B[SDK: verified package or bundle]
  B --> G
```

A concrete supported route is recorded demonstrations → native robomimic
training/evaluation → verified model release → SDK workflow package → RoboGoGoGo
native simulation. Public-data training can start in RoboPolicy without a
workbench installation. The current release-to-package converter supports verified
robomimic bindings; other model families require their own verified target pairing.

Suggested authoring locations are `runs/datasets/`, `runs/training/`,
`runs/releases/` and `runs/packages/`. These are conventions, not discovery APIs.
RoboGoGoGo registers imports through Models/Packages and manages `W/jobs/`,
`W/evaluations/`, `W/drafts/` and `W/packages/`. Users do not register content by
copying it into managed object directories. [Exact storage/import map](data-formats.md).

## Evolution and acceptance

SDK software versions and wire schema versions are independent. SDK 0.6 adds
ownership/portability metadata to the existing `robogogogo-data-formats-v1`
catalog; it does not alter package-v1, bundle-v1, release-v1 or episode bytes.
Existing artifacts and native checkpoints remain readable through their existing
supported adapters. No data migration or experiment rewrite is required.

A breaking semantic or payload change needs a new schema version, an explicit
reader/migration policy and fixtures for old supported artifacts. Do not silently
change units, feature ordering or normalization under an existing identity.
Publish changed package content as a new immutable version and update downstream
pins. Local paths, credentials, tenant IDs and provider details stay outside
shared portable identities.

Changes to this boundary are accepted with local checks of SDK imports and
verification, RoboPolicy export → RoboGoGoGo import, tamper rejection, unsupported
pairing rejection and storage projection round trips. Tests of S3/R2 fixtures are
reported as fixtures; native execution evidence names the actual tested pairing.
Cloud deployment and general cross-robot adaptation require their own acceptance
work. No GitHub Actions configuration is required for these checks.

[Recorded v1 conformance](validation/data-standard-v1.json) covers an actual trained
release exported through RoboPolicy, installed in three fresh RoboGoGoGo workspaces
and projected through storage fixtures with identical manifest identity. It also
records package/release regression tests and desktop/mobile Help verification.

## Physical observations and conditions

SDK 0.9 defines `robogogogo-physics-v1` and `pick-place-contact-v1`. TaskConfig
`kwargs.physics` selects physical inputs and reset conditions. The state layout
and action meanings define policy compatibility; mass/friction conditions remain
separate experiment metadata. Per-step diagnostics align with recorded actions.
[Units, semantics and storage](physics-learning.md#physical-settings-and-observations).
