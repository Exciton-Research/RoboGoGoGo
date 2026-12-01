# Application navigation

Start `./robogogogo` or `make robogogogo` from a checkout. An installed Python
package provides the `robogogogo` command. All three open the same application
at `http://127.0.0.1:8765/workbench/`.

- **Workbench:** settings on the left, React Flow graph in the center, robot scene on the right.
- **Robots & assets:** native scene and object library within the current workspace.
- **Models:** compatible learned-policy recipes, guided checkpoint inspection/import and planner starters.
- **Packages:** install versioned environment, policy, pipeline, workflow and settings content; open workflows and export portable ZIPs.
- **Datasets:** episode selections, quality notes, local LeRobot export and updated-checkpoint retests.
- **Runs:** jobs, logs, recordings, exports and fresh-run comparison.
- **Examples:** recorded VLA, motion check, local OpenVLA and data collection workflows.
- **Help:** first-run steps, controller explanations and setup guides.
- **Settings:** installation/runtime diagnostics, recorded self-test and local provider connections; keys stay outside workflow exports.

Robots & assets and Runs keep the editor open. Jobs run in the Python service.
Leaving for Examples or Help does not cancel them; returning restores the selected
job, logs, cancel control and camera updates. The header links to active jobs.
Draft edits flush to browser storage on navigation, including recent changes
that precede the normal save debounce.

The **Templates** tab groups starters into **Start here**, **Run learned policies**
and **Experimental transfer**. Each card states its behavior and setup requirements.
For an environment-specific list, use **Choose compatible template** on its library
card or the current robot panel. Recorded scenes can use it to create a live setup.
Recorded examples replay saved data; motion checks and random data collection do
not interpret language goals. Learned-policy starters run fresh inference.

Example cards open a starter graph for review. They do not install environments,
download a model or execute a run. A `?template=` link is consumed once so a later
refresh preserves edits instead of resetting the graph.

The frontend reads `/api/app` for application details and active-run navigation.
This endpoint does not create a simulator or load a model. The Python package
includes the frontend archive, so running the app does not require Node.js.

**Help → Data formats and storage** shows the shared SDK reference, the actual
server workspace, each format's import route and the direct robopolicy ZIP export
command. See [the complete format guide](data-formats.md) for schemas and examples.

## Commands

```sh
make robogogogo PORT=8876 ARGS="--no-browser"
make setup
make check
make help
```

Run `robogogogo --help` for launcher options. For a remote server, forward its
port, for example `ssh -L 8765:127.0.0.1:8765 your-server`.

## Migration

The application command changed from `robogo` to `robogogogo` in 0.10. The
standalone Panda and Mobile Duo prototype apps, launchers and pages were removed.
Panda remains a robot choice in the native simulator integrations. Use the
workbench for all current policy evaluation and data collection workflows.

Existing workbench jobs, workflow JSON, recordings and model caches retain their
locations and formats. Historical validation records describe their recorded
versions and do not advertise current application features.
