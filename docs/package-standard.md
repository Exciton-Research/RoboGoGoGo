# Portable packages: local refactor

Status: implementation in progress. This document specifies the local public
platform boundary. Deployment planning and operational configuration are kept
outside this repository.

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
