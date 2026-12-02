# Develop a RoboGoGoGo integration

An integration connects an upstream tool to a declared part of the experiment
loop. Environment adapters execute tasks and record experience. Policy adapters
produce actions. RoboPolicy owns learning; RoboAgent owns candidate selection
and improvement coordination. Public directories supply discovery links and do
not automatically install or implement adapters.

The first extension milestone supports installed third-party environment
adapters in native workflow execution, a read-only integration inventory, and a
local conformance checker. Existing policy recipes retain their pinned native
runtimes and observation/action checks.

The [local validation record](validation/environment-plugins-v1.json) covers a
built external adapter wheel, native child-process execution, recording and the
bundled browser UI. Use the current source checkout for this milestone; the
existing v0.20.0 release tag predates the integration commands.

The next implemented expansion connects released Stable-Baselines3 / SB3 Contrib
TQC actors to Panda-Gym pushing and pick-and-place, with CPU execution and 40
fresh native recordings. [Run guide, contracts and validation](trained-panda.md).
This is a policy/environment integration; a TQC training backend in RoboPolicy
remains future work.

## Inspect existing integrations

Open **Settings → Integrations**, or run:

```sh
robogogogo integrations list
robogogogo integrations list --json
```

`GET /api/workbench/integrations` exposes the same catalog. Discovery reads entry
point/distribution metadata and reviewed policy recipes; it does not import
plugin factories, start simulators, install packages or download model weights.
The result includes adapter IDs, plugin distribution versions and dependencies,
runtime ownership, exact recipe checkpoint revisions and recorded validation
scope.

| Level | Meaning |
|---|---|
| Listed | An upstream resource is identified; no executable adapter is claimed |
| Inspectable | Adapter or recipe metadata is available; execution is not established |
| Runnable | Execution was exercised for a declared configuration |
| Validated | Recorded checks cover a named pairing under explicit conditions |

An installed environment plugin initially appears as **Inspectable**. A local
conformance report establishes environment I/O/recording evidence for its exact
configuration; it does not automatically promote every task or policy pairing.
Reviewed policy recipes retain their existing native validation scope. Their
catalog level does not mean weights, assets or compatible dependencies are
already available on this machine. Use installation diagnostics and run the
specific workflow to establish local readiness.

## Register an environment adapter

Publish an independently versioned Python distribution with an entry point:

```toml
[project.entry-points."robogogogo.environments"]
my-simulator = "my_adapter:create_environment"
```

The factory accepts `TaskConfig` and returns an object implementing
`workbench.contracts.Environment`: `reset(seed)`, `step(action)`, `close()`, and an
`EnvironmentSpec` published after reset. Keep simulator imports inside the
factory or adapter methods so discovery remains lightweight.

The backend ID must be unique and contain letters, digits, underscores, dots or
hyphens, starting with a letter or digit. Built-in backend and managed runtime
names are reserved. Duplicate IDs fail explicitly instead of choosing a provider
based on installation order.

Install the adapter **in the interpreter that launches the workbench**. In this
milestone, plugin environment jobs use that interpreter in child processes.
Plugin dependencies are user-installed; the workbench does not guess an installer
or silently install code from an environment/content package. Separate external
plugin interpreters and a remote worker protocol remain future work. Existing
built-in simulator/model runtime isolation is unchanged.

Environment JSON, including JSON supplied through an environment or workflow
package, selects the installed adapter through `backend`. Content packages keep
the existing five kinds and carry data/configuration; the Python distribution
supplies executable code. No frontend preset table edit is required. A job keeps
an `environment-plugin.json` artifact naming the installed adapter distribution
and version; this is runtime provenance, not an implementation/content hash.

## Run the independent adapter example

The [Pendulum plugin](../examples/integrations/pendulum-plugin/) is a minimal
separate distribution using the existing Gymnasium bridge. In an existing
workbench development environment with Gymnasium installed:

```sh
python -m pip install --no-deps ./examples/integrations/pendulum-plugin
python -m robogogogo integrations list --json
python -m robogogogo integrations check-environment \
  --config examples/integrations/pendulum-plugin/task.json \
  --output runs/integrations/pendulum-001 --seed 0 --steps 4
python -m robogogogo.workbench workflow \
  examples/integrations/pendulum-plugin/workflow.json \
  --workspace runs/integrations/pendulum-workbench-001
```

Use new output directories. `--no-deps` assumes the declared dependencies are
already installed; omit it in a suitable fresh environment to resolve them.
The workflow can also be imported in the visual workbench; its task uses
`example-pendulum`. The example applies zero torque and demonstrates integration,
not a trained balancing policy. Its environment has no task-success evaluator,
so success remains unknown.

## Check conformance before connecting a policy

The checker resets twice, verifies the serializable environment contract, sends
bounded zero actions, checks observation/action shapes and control timestamps,
records an episode and reopens every recorded camera frame. It saves:

- `report.json`: configuration, adapter metadata, software versions, contract
  hash, completed checks and an explicit passed/failed result.
- `episode.zip`: aligned actions and observations, with an archive hash in the
  report, using the existing episode schema.

Failed checks retain their diagnostic report and close the environment. Existing
output directories are rejected to preserve earlier evidence. The repeated-seed
state comparison is reported separately; it does not prove visual determinism.
The check runs in the invoking interpreter and may initialize native physics or
rendering. Use the selected runtime's interpreter and an external process timeout
when testing slow or potentially unresponsive native dependencies.

A passing check verifies I/O and recording structure. It cannot establish that
units, reference frames or task meanings are physically correct. Declare those
semantics, camera calibration, joint ordering, control rate and success evaluator
explicitly. Policy compatibility, learning improvement, cross-robot transfer and
physical deployment each require their own independent evidence.

## Next integration milestones

1. Add explicitly selected external plugin runtimes with version/implementation
   identity checks across the server/worker boundary.
2. Apply the same inspectable contracts to independently distributed policy and
   learning adapters, preserving native framework artifacts.
3. Complete acquisition → RoboPolicy update → fresh RoboGoGoGo evaluation through
   a declared pairing, retaining failures and earlier competence.
4. Test whether collected experience reduces adaptation cost on held-out tasks
   or environments against a frozen parent and a fixed learning procedure.

Integration breadth supports that learning experiment; a larger catalog alone
is not evidence of general robot intelligence or RSI.
