# Data formats and where to put them

The [shared data standard](data-standard.md) defines component ownership,
compatibility gates and reuse across local, remote and hosted environments.
This guide maps those contracts to concrete files and import routes.

Use **portable packages** to share an executable environment, policy, pipeline,
workflow or settings profile. Use **model releases** to share inference weights,
their native binding and evidence. Training datasets and recordings retain their
own formats. A file's purpose and schema determine its loader; a ZIP extension
alone does not identify a package.

The independent `robogogogo-sdk` owns the package manifest and entry JSON Schemas,
file verification, archive export and the format/storage catalog. robopolicy uses
these same contracts when exporting. The application additionally checks installed
dependencies, graph connections, native adapters and observation/action semantics.
Schema validation describes structure; it does not establish model capability.

Storage adapters preserve these contracts. SDK `PackageReference` uses the
existing `{id, version, sha256}` dependency identity; `BlobReference` uses the
existing `{sha256, bytes}` file-inventory identity. A filesystem path, database
row ID, bucket/key, signed URL or queue message is a location/operational envelope,
not a different package or robot data format. Such fields remain outside portable
references. Preserve raw manifest bytes when storing them elsewhere: normalizing
JSON for database indexing does not preserve its original SHA256.

## Storage and discovery

**W** below means the workspace on the machine running the Python server:

| Launch | Default W |
|---|---|
| `./robogogogo` from a checkout | `<checkout>/runs/visual-workbench` |
| Installed `robogogogo` | `~/.local/share/robogogogo` |
| Launch with `--workspace /path/to/workspace` | The chosen absolute directory |

**Help → Data formats and storage** shows the actual server workspace. Local
paths in Packages/Models refer to that server, even when the browser is elsewhere.
Only installed packages and managed records are discovered automatically. Keep
authored packages, downloaded releases and datasets wherever convenient, then use
the appropriate import route. Do not copy files into the immutable object store
or hand-edit job records to register them.

| Part | Format / defining files | Where to store it | Load into robogogogo |
|---|---|---|---|
| Robot, task, scene, cameras and controller configuration | Environment package: `entry.json` with `presets[].config` (`TaskConfig`) | Author under `packages/<name>/`; managed copies under `W/packages/objects/` or `W/packages/bundles/` | **Packages → Install**; presets then appear in **Robots & assets** |
| Model or policy component | Policy package: `entry.json` with `policy` descriptor or curated `recipe` metadata | Same package authoring/store locations; explicitly inventory weights/assets if included | Install package, then reference its exact dependency from a workflow; recipe metadata uses its declared adapter |
| Reusable graph component | Pipeline package: `entry.json` with `graph`, `inputs`, `outputs` | Same package locations; install dependencies first | Compose a `pipeline` node in a workflow package |
| Complete experiment | Workflow package: `robogogogo-workflow-v1` entry | Same package locations | **Packages → Open package workflow** |
| Execution defaults | Settings package: `steps`, `seeds`, `camera_size`, `device` | Same package locations | Select the profile in Packages before opening the workflow |
| Complete dependency set | Bundle ZIP: `bundle.json` and `packages/<manifest-sha>/` inventories | Managed snapshot at `W/packages/bundles/<bundle-sha>/` | **Packages → Verify and install package** installs the root and all dependencies together |
| Inference weights and their evidence | `robopolicy-model-release-v1`: `release.json`, `workbench.json`, native weights/processors, provenance and `results/evaluation.json` | Suggested `runs/releases/<model>/<version>/`; managed copies under `W/models/releases/<cache-key>/` | **Models → Hugging Face model releases → Inspect release**, using a local directory or Hub ID; or convert to a package |
| Editable local graph | JSON with `schema: robogogogo-workflow-v1`, `name`, `nodes`, `edges` | Any file you choose; linked snapshots under `W/drafts/<snapshot-id>.json`, with browser autosave as a fallback | **Workbench → Import workflow JSON**; process paths may need regeneration after moving |
| Recorded simulation episode | ZIP with `episode.json`, `trajectory.npz`, optional `diagnostics.json`, `rgb/<camera-index>/<frame>.png` | Created under `W/jobs/<job-id>/<rollout-node>/run/` | **Runs → replay/inspect**, **Datasets → select episodes**; this ZIP is not a package ZIP |
| Training dataset | Native LeRobot dataset or robomimic HDF5; robopolicy downloads add `dataset-source.json` | Suggested `runs/datasets/<name>/`; downloaded native files are under its `data/` directory | Feed the dataset directory to robopolicy; dataset files are not executable model packages |
| Exported dataset and training contract | Native LeRobot files plus `robogogogo.json` (`robogogogo-lerobot-export-v1`) | Export node: `W/jobs/<job-id>/<dataset-node>/dataset/`, or a chosen CLI destination | Train with native tools; **Models → Import and check your policy → ACT training dataset contract** accepts `robogogogo.json` |
| Evaluation | Release `robopolicy-results-v1`; application suite `robogogogo-evaluation-v1` | Release `results/evaluation.json`; managed suites `W/evaluations/<id>/evaluation.json` | Inspect evidence with its release; suites execute the declared task × policy × seed protocol |

Robot/asset descriptors are currently part of environment packages and native
adapter metadata. There are no separate `robot`, `asset`, `dataset` or `model`
package kinds. URDF/XML/meshes can be inventoried data referenced with
`package://self/assets/...`; a supported installed adapter must know how to use
them. Merely including a robot mesh or model configuration does not add an adapter.

## Online training state

Online requests, native environment definitions and resumable SAC/HER checkpoints
are documented in [online learning](online-learning.md). Managed runs live under
`W/learning/<id>/`, with learner outputs in `work/`; completed inference releases
live under `W/models/local/online-<id>/0.1.0/`. A checkpoint contains replay and
optimizer state; a portable release contains only inference data and evidence.
Both use the shared native state/action binding.

## One package envelope, five entry contracts

```text
my-package/
  package.json          # Identity, kind, platform range, dependency pins, inventory
  entry.json            # Content matching the declared kind
  LICENSE               # Preserve applicable license/attribution files
  assets/...            # Optional, explicitly inventoried data
  release/...           # Optional, explicitly selected verified model release
```

`package.json` uses `schema: robogogogo-package-v1`, a namespaced `id` such as
`mylab/lift`, `version` (`major.minor.patch`), `kind`, `name`, `description`,
`license`, `platform: {min, max_exclusive}`, `entry`, `dependencies` and `files`.
Every inventory item has `bytes` and `sha256`. A dependency has the exact `id`,
`version` and manifest `sha256`. The manifest does not hash itself; installation
and locks identify it by its SHA256. Different bytes require a new package version.

| Kind | Required entry shape | Minimal meaning |
|---|---|---|
| `environment` | `{"presets":[{"name":"...","description":"...","config":{...}}]}` | TaskConfig requires `backend`, `task`, `instruction`; optional robot/camera names, positive `control_hz`, `max_steps`, `[height,width]` and native `kwargs` |
| `policy` | `{"policy":{"kind":"zero"}}` or `{"recipe":{...}}` | Executable policy descriptor or metadata for an installed curated adapter; a recipe alone is not an executable checkpoint |
| `pipeline` | `{"graph":{...},"inputs":{},"outputs":{"run":{"node":"simulate","port":"run"}}}` | Reusable workflow graph with typed exported node ports |
| `workflow` | `{"schema":"robogogogo-workflow-v1","name":"...","nodes":[...],"edges":[...]}` | Complete graph; every edge names source/target nodes and source/target ports |
| `settings` | `{"steps":400,"seeds":[0],"camera_size":[128,128],"device":"auto"}` | Any subset of these portable defaults; no credentials, server addresses or personal paths |

Workflow/pipeline nodes have `id`, `type`, optional `position: {x,y}` and object
`parameters`. The application validates their node-specific parameters and typed
ports. Environment/policy dependency nodes use
`{"kind":"package","package":"mylab/component","version":"0.1.0"}` in
parameters. Pipeline nodes use `{"package":"mylab/pipeline","version":"0.1.0"}`.
The enclosing package's dependencies must pin those identities and their hashes.

Within content, use `package://self/path` or `package://mylab/dependency/path`.
Host paths are resolved only when compiling an installed graph. The resulting
`robogogogo-package-lock-v1` pins every transitive package; a selected settings
profile has its own lock. Share the source package/ZIP rather than the graph with
resolved host paths. Dependency packages are separate artifacts and must be
installed first for a single-package ZIP. Choose **Export with dependencies** or
CLI `export --include-dependencies` for a self-contained bundle instead.

## Share a complete workflow in one file

After installing the source workflow and its components, export the exact set:

```sh
./robogogogo package export --id example/pendulum-workflow --version 0.1.0 \
  --include-dependencies --output runs/pendulum-bundle.zip
```

Another workspace needs only that one file:

```sh
robogogogo package --workspace runs/another-workspace install runs/pendulum-bundle.zip
```

The Packages page provides the same **Export with dependencies** action. Import
uses its ordinary package path and size-budget controls. The complete bundle is
verified and staged before it becomes visible. A conflicting installed version,
changed file or invalid graph rejects the installation without publishing any
new components. Reimporting identical content does not duplicate library entries.
Existing single-package ZIPs continue to work and keep their original inventory.

```text
experiment-bundle.zip
  bundle.json
  packages/<root-manifest-sha>/package.json
  packages/<root-manifest-sha>/entry.json
  packages/<dependency-manifest-sha>/package.json
  packages/<dependency-manifest-sha>/entry.json
  ... exact declared assets, licenses and inference weights ...
```

`bundle.json` uses `schema: robogogogo-package-bundle-v1`, `root` and `packages`.
The root and every package reference contain `id`, `version`, `sha256`. It includes
exactly the transitive closure: no missing, conflicting or unrelated packages.
Original manifests and their file hashes remain unchanged. The SDK ships
`bundle-v1.json`, `bundle_schema()`, `verify_bundle(directory)` and
`robogogogo_sdk.bundles.export_bundle(...)`, without simulator/application imports.
Limits are 256 distinct package IDs, 65,537 total files, and the application's
selected aggregate import byte budget (2 GB by default, at most 100 GB).

A selected opening/settings profile is included only if it is a declared package
dependency; otherwise transfer it separately. Runtime adapters, installed Python
environments, credentials and workspace caches are not bundled. A bundle is a
transport envelope for existing package kinds, not another executable adapter.

[Recorded integration](validation/bundles-0.4.json) transferred the four-component
example into another workspace with its exact lock, then executed 50 native
Pendulum steps with changing state. Browser checks also covered one-step import,
unique library entries, dependency ZIP download and the opened workflow's saved
lock. This validates transport/execution interfaces; zero-action Pendulum is not
evidence of learned control or task success.

The default simulation horizon is 400 steps. Profiles and evaluation exports are
limited to 1–32 distinct seeds below 2^32 and 1–10,000 steps. A settings override
changes the requested run; it does not change the publisher's recorded protocol.

Schemas ship in the [SDK schemas directory](../packages/robogogogo-sdk/src/robogogogo_sdk/schemas):
`package-v1.json` for manifests, `content-v1.json` for environment/policy/pipeline/
workflow entries and TaskConfig, and `settings-v1.json` for defaults. Entry
contracts are selected by the package-v1 manifest's kind; existing entry documents
do not need a new discriminator field.

```python
from robogogogo_sdk import data_formats, entry_schema, manifest_schema, verify_package
from robogogogo_sdk.builders import seal

schema = entry_schema("environment")   # Standalone JSON Schema for tools/editors
verify_package("packages/my-environment")
# After editing entry/assets, seal(...) regenerates package.json. Update dependency
# pins in downstream packages; installed identities cannot be overwritten.
```

The executable examples in [examples/packages](../examples/packages/README.md)
cover all five kinds and exact dependency composition. SDK inspection imports
neither the app nor simulators/model frameworks. Structural schemas do not replace
native execution checks, graph validation or contract validation.

## What observations, actions and recordings mean

At runtime, `EnvironmentSpec` contains the TaskConfig, backend/runtime versions,
ordered `state_names` and `action_names`, per-action low/high bounds,
`action_semantics`, named RGB `camera_shapes` and task metadata. Actions must be
finite vectors within the declared bounds. Semantics retain units, reference
frames, controller/frequency and gripper conventions; matching dimensions alone
is insufficient. See [the runtime contract](../src/robogogogo/workbench/contracts.py).

An observation contains finite robot state, RGB HWC uint8 images and a timestamp.
An episode of T actions contains T+1 aligned states/images and T transition rows:
actions, rewards, terminated/truncated and success/success-known flags. Unknown
success remains unknown. Diagnostics/evaluator state are separate from policy
observations. LeRobot export preserves current/next alignment and adds the exact
dataset contract and source episode hashes in `robogogogo.json`.

Native datasets/checkpoints are intentionally preserved: robomimic HDF5/native
checkpoints, LeRobot configs/processors/safetensors and the optional GoalBC
`robopolicy-artifact-v1` are distinct. Their existing readers validate them; they
are not all package entry JSON Schemas. Package structure does not convert one
embodiment, action normalization or model architecture into another.

## robopolicy → robogogogo directly

After native training and evaluation, prepare an immutable release. From a
robopolicy checkout, install `python -m pip install -e '.[packages]'`, then:

```sh
robopolicy release prepare --artifact runs/lift-trained \
  --evidence runs/lift-evaluation/evaluation.json --model-id my-lift \
  --version 0.1.0 --license apache-2.0 --output runs/releases/my-lift/0.1.0
robopolicy release package --release runs/releases/my-lift/0.1.0 \
  --id mylab/lift --version 0.1.0 --archive --evaluation \
  --output runs/packages/lift.zip
```

In robogogogo, enter that ZIP's server path in **Packages → Install**, then
**Open package workflow**. The same path works through the checkout CLI:

```sh
./robogogogo package install /path/on/server/lift.zip
./robogogogo package list
```

`--kind environment` / `--kind policy` export reusable components; omit
`--evaluation` for those kinds. Without `--archive`, output is an installable
directory. Without `--evaluation`, a workflow uses one 400-step demonstration.
No robogogogo installation is required in robopolicy's export environment.

The current release converter supports verified robomimic native bindings. SO-100
ACT releases remain explicitly unpaired until their simulator/controller mapping
is verified. GoalBC uses `robopolicy export-workflow` with its local interpreter.
An ordinary native training directory is not automatically a portable release.
The [robopolicy producer guide](https://github.com/RoboGoGoGo/RoboPolicy/blob/main/docs/data-formats.md)
maps its dataset/run/checkpoint/release outputs to these consumers.

For a machine-readable reference, run `./robogogogo package formats` or
`robopolicy formats`, or read `GET /api/workbench/formats`. The same SDK catalog
supplies the Help table. Personal settings stay in `W/settings/connections.json`,
managed dependencies in `W/environments/`, and caches stay local; none belong in
portable inventories.

Qualified dependency updates can select a new runtime profile directory, such as
`W/environments/sb3-panda-torch213/`, while retaining the previous directory.
These are machine-local execution settings, separate from portable package
identity. A fresh rerun uses the current qualified profile; existing recordings
keep the actual versions captured in their environment contract and job receipt.
[Profile selection and preserved setups](trained-panda.md#qualified-runtime-update).
