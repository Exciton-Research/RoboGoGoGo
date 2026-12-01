# Five package kinds, one composed example

These small, licensed packages are complete examples of the shared v1 format.
They contain configuration only. Zero actions in native Gymnasium Pendulum test
interfaces; they do not claim a learned policy or successful balancing.

From the robogogogo checkout, install in dependency order:

```sh
./robogogogo package install examples/packages/pendulum-environment
./robogogogo package install examples/packages/zero-policy
./robogogogo package install examples/packages/pendulum-pipeline
./robogogogo package install examples/packages/pendulum-workflow
./robogogogo package install examples/packages/short-settings
```

Open Packages, select **example/pendulum-workflow**, optionally select
**example/short-settings**, then **Open package workflow**. The environment and
policy packages supply the pipeline's task/control nodes; the workflow connects
the pipeline's `run` output to an episode report. Native runtime setup happens
only when the workflow runs. The profile requests 50 steps instead of 400.

Inspect each `entry.json` and `package.json`. Dependency IDs/versions and manifest
hashes are exact. Editing a component requires resealing it with
`robogogogo_sdk.builders.seal`, updating dependent pins and choosing a new version
if the identity was already installed. Exporting just the workflow ZIP does not
include its three dependencies; transfer and install them in the same order.

See [the format and storage reference](../../docs/data-formats.md) for schemas,
native data/model formats, server workspace paths and robopolicy release export.
