# Portable packages: local refactor

Status: implementation in progress. This document specifies the local public
platform boundary. Deployment planning and operational configuration are kept
outside this repository.

For the user-facing contracts, schemas, examples and exact import/storage routes,
start with [Data formats and where to put them](data-formats.md). SDK 0.3.0 adds
entry validation for all five package kinds and independent ZIP export, shared
with robopolicy; the package-v1 envelope and existing valid entries are preserved.

SDK 0.4.0 adds `robogogogo-package-bundle-v1`: one root plus its exact transitive
dependency inventories. **Export with dependencies** and CLI
`export --include-dependencies` create a self-contained ZIP. The ordinary package
installer verifies every component and graph before publishing the entire set in
one atomic directory rename. Single-package exports retain their original format.

## Delivered local milestone: v0.20.0

- Independently buildable `robogogogo-sdk` v0.1.1, with JSON Schema and a verifier
  that imports no application, simulator or model framework.
- Immutable local store, exact dependency locks, directory/ZIP installation and
  export. Package compilation resolves file references on the executing host.
- Packages GUI, CLI, installed environment/workflow discovery and settings profiles.
- Typed reusable pipelines and environment/policy dependency nodes compile to the
  existing execution graph; saved drafts preserve package locks.
- Eighteen bundled packages contain the default environment presets, model recipe
  metadata, workflow examples and execution defaults. The legacy public IDs and
  execution behavior remain available.
- Explicit conversion of a verified native model release into a portable workflow,
  environment or policy package. Raw training directories are never scanned.

Executable simulator/model adapters and runtime installation tables remain in the
application during this milestone. Curated model-recipe packages describe the
existing supported adapters; they do not install arbitrary model architectures.
Independent adapter distributions and a remote worker protocol remain migration
work. Package Hub distribution is also future work; existing model-release Hub
downloads remain available. These limits are intentional and are not claims of
completed cloud support.

The [local validation record](validation/packages-0.20.json) records the exported
and reimported Lift package reproducing the reference 45-step success and 400-step
timeout, with changed state and camera frames. These checks reuse the reference
seeds and do not increase the model's benchmark trial count.

## Use the local package library

SDK 0.2.0 also supports independent release authoring. In a robopolicy checkout,
install its optional `packages` extra, then export without installing the
application or simulator:

```sh
robopolicy release package --release models/lift --id example/lift-evaluation \
  --output runs/lift-package --evaluation
```

This uses the same converter as `robogogogo package from-release`. The default
workflow is one 400-step demonstration; `--evaluation` preserves the release's
recorded reset seeds and step cap, including the native environment horizon.
The workbench accepts at most 32 distinct seeds below 2^32 and 10,000 steps;
larger protocols fail explicitly. Environment/policy components do not accept
`--evaluation`. Invalid or unsupported releases leave no partial output package.
The independent [SDK guide](../packages/robogogogo-sdk/README.md) describes the
Python API. This adds an authoring path, without changing published model scores.

The [SDK 0.2 integration record](validation/packages-sdk-0.2.json) covers a package
authored by the built robopolicy wheel without installed training/simulation
frameworks, ZIP transfer and native replay in another workspace. The replay
matched the existing 45-step success and 400-step timeout, with changing state
and camera frames. It reused the verified runtime and cached assets.

Launch the workbench and open **Packages**. Bundled content is registered locally;
install another package directory or exported ZIP, select an optional settings
profile and choose **Open package workflow**. Installed environment packages also
appear in the environment library. **Export portable ZIP** shares only the verified
inventory. Single-package imports require exact dependencies first; a bundle
installs the complete set together.

From a checkout, `./robogogogo package` uses the same workspace as the source
launcher. In an installed environment, use `robogogogo package --workspace <path>`.

```sh
./robogogogo package list
./robogogogo package inspect examples/my-package
./robogogogo package install examples/my-package
./robogogogo package export --id example/my-workflow --version 0.1.0 \
  --output runs/my-workflow.zip
```

The paths and IDs above are placeholders for your own package. To create a real
package from a compatible downloaded model release:

```sh
robogogogo package from-release --release models/lift --id example/lift-demo \
  --output runs/lift-package
robogogogo package --workspace runs/first install runs/lift-package
robogogogo package --workspace runs/first export --id example/lift-demo \
  --version 0.1.0 --output runs/lift-demo.zip
robogogogo package --workspace runs/second install runs/lift-demo.zip
```

Use `--kind environment` or `--kind policy` for an environment/policy package.
For a directly editable example, inspect `src/robogogogo/builtin_packages/`.
The installed Python wheel carries these same package files. A complete package
contains `package.json`, its JSON entry, license and exact declared files.

`package workflow --id ... --version ... --output ...` generates a local execution
graph. Its resolved filesystem paths belong to that workspace. Share the portable
package ZIP rather than that materialized execution graph.

Pipeline entry documents wrap the ordinary graph in `graph`, `inputs` and `outputs`.
Each exported port maps to `{ "node": "node-id", "port": "run" }`; port names retain
their artifact types. Workflow pipeline nodes reference a declared dependency with
`parameters: { "package": "example/component", "version": "0.1.0" }`. Environment and
policy nodes use `kind: "package"` with the same dependency reference. Native policy
packages contain a `policy` descriptor; curated recipe packages contain `recipe`
metadata and use their compatible model workflow.

Settings profiles allow `steps`, `seeds`, `camera_size` and `device`. Explicit step
defaults update the rollout and native environment horizon together. `auto` preserves
the model's declared device; the current native release adapter uses CPU. Settings
profiles never change the publisher's recorded evaluation protocol or success score.

## Architecture and compatibility

Separate a small SDK, reusable content packages, executable runtime adapters and
the application. The SDK provides versioned JSON schemas, package verification,
portable references and worker interfaces without importing a simulator or GUI.
Content packages describe environments, policies, reusable pipelines, complete
workflows or shareable settings. Independently versioned adapters supply code.

The platform manages installation, discovery, dependency locks, graph compilation,
execution, progress and artifacts. It must be possible to add a conforming content
package without editing the frontend or a built-in preset table.

Preserve current TaskConfig, observation/action contracts, process policies and
workflow JSON during migration. Robot actions retain their units/reference frame,
named state fields, cameras, frequency and gripper convention. A changed goal does
not create an independent success evaluator or language capability. Keep the
default simulation horizon at 400 steps.

## Package format

`package.json` declares the schema version, namespaced ID, semantic version, kind,
license, compatible platform range, entry document, exact dependency identities
and every distributable file's byte size/SHA256. The manifest does not hash itself;
the dependency lock records its hash. Entries and referenced files remain data.

Use relative `package://self/path` references within a package. References to
dependencies use their namespaced package ID; versions and manifest hashes are
resolved from the lock. Resolve host paths only when constructing a local run.
Shared manifests and graphs never store interpreter paths, cache roots or user
directories. Installing a new version cannot overwrite an existing identity with
different contents. Failed verification must leave no partial installed package.

| Kind | Entry document |
|---|---|
| environment | Environment presets and declared task/controller capabilities |
| policy | Model/processor references and required native environment contract |
| pipeline | Reusable typed graph with declared inputs/outputs |
| workflow | Complete executable graph referencing packages |
| settings | Portable camera/recording/execution defaults |

Settings packages contain an explicit allowlist of portable defaults. Personal
credentials, connections, local paths and private endpoints stay in workspace
settings. Exports copy only manifest-listed, verified content, preserving licenses.
Model weights and recordings are shared only through an explicit package inventory;
they are never included by scanning a developer's workspace.

## Implementation sequence

1. Independently buildable SDK, package schema, verification and synthetic fixtures.
2. Immutable local store, dependency locks, CLI import/export and package references.
3. GUI package library and dynamic environment/workflow catalogs; settings profiles.
4. Portable robomimic Lift package created from an existing verified release, tested
   after export/import into a second workspace with matching reference outcomes.
5. Independent native adapter distributions and schema-driven runtime/node discovery,
   followed by backend-by-backend migration with compatibility shims.
6. Typed pipeline composition and a stable local worker request/event/artifact
   interface suitable for a future remote executor.

Record each delivered milestone and its limitations. The first local slice must
work end to end; declaring a schema alone is insufficient. Existing integrations
remain supported until their replacements pass the same execution checks.

## Acceptance checks

- No simulator/model/UI imports are needed to inspect and validate a package.
- A separate author can install an environment/workflow without a platform patch.
- Exported packages and locks contain no machine-specific paths or credentials.
- Package tampering, dependency conflicts and escaping paths fail before execution.
- A moved Lift package produces moving physics/camera recordings and preserves the
  reference success/timeout outcomes. These are integration checks, not new trials
  to add to the model's benchmark score.
- CLI, API and GUI agree on the installed inventory and exact package versions.
- Built wheels/source archives and public changes pass publication checks.
