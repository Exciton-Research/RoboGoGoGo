# App navigation and local services

RoboGoGoGo opens the general robotics workbench at `/workbench/`. Shared
navigation is available on every app page:

- **Workbench:** left settings, center React Flow graph, right robot scene.
- **Robots & assets:** scene/object library within the current workspace.
- **Runs:** jobs, logs, recordings and exports.
- **Examples:** recorded rollouts, motion checks, local model workflows,
  data collection, and optional Panda/prototype tools.
- **Help:** first-run steps, controller explanations and setup guides.

Robots & assets and Runs keep the editor open. Jobs run in the Python service.
Leaving for Examples or Help does not cancel them; returning restores the selected
job, logs, cancel control and camera updates. The header links to active jobs.
Draft changes flush to browser storage on navigation, including recent edits
that precede the normal save debounce.

Example cards open a starter graph for review. They do not start installation,
download a model, or execute a run. A `?template=` link is consumed once so a
later refresh preserves edits instead of resetting the graph.

## Local services

The interfaces share navigation and the packaged frontend. Native backends stay
with their own local services:

| Service | Launcher | Default port | Home |
|---|---|---|---|
| Main workbench | `robogo` | 8765 | `/workbench/` |
| Standalone Panda | `robogogogo-demo` | 8766 | `/examples/panda/` |
| Prototype Studio | `robogogogo-studio` | 8767 | `/simulation/` |

Every launcher accepts `--port`; explicit custom ports remain supported. Before
0.9 all three defaulted to 8765. Separate defaults let them run alongside one
another. Root URLs redirect to each service's own home.
The setup page starts the small prototype simulation with `JAX_PLATFORMS=cpu`
so it leaves the GPU available for policy inference.

The frontend reads `/api/app` before mounting tools that need a service's APIs.
This endpoint does not create a simulator or load a model. An unavailable tool
shows its launch commands and address. Its page does not poll unavailable Panda,
prototype, telemetry or execution APIs. Panda availability also checks whether
its native packages are installed.

The Panda service retains its object library, import controls and recordings.
The prototype retains `/simulation/`, `/workflow/`, `/hardware/` and `/execution/`.
These are optional reference-design tools. Their workflow overview is distinct
from the general workbench's node graph.

## Start an optional tool

Use a local Python virtual environment. The pages include optional dependency
and explicit asset setup commands. See [Panda setup](demo.md) and
[prototype setup](installation.md). Complete Python packages include the frontend;
only frontend development/builds need Node.js. A clean Git/Python install uses
the tracked UI archive for all three services, extracting it into the local
workspace when generated frontend files are absent.

Run directories, model caches, episode formats and workflow JSON remain unchanged.
This organization does not add policy architectures or make a scripted example
follow arbitrary language goals.

For remote use, forward each service you start, for example:

```sh
ssh -L 8765:127.0.0.1:8765 -L 8766:127.0.0.1:8766 -L 8767:127.0.0.1:8767 your-server
```

Then use the corresponding localhost address in your browser.

![Examples grouped into workbench workflows and optional standalone tools](images/application-examples.png)
