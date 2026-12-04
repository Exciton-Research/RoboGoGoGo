# RoboGoGoGo documentation

Start with the [installation guide](installation.md), then open the
[visual workflow workbench](visual-workflows.md).

- [Reliability and support](support-policy.md): verified scope, diagnostics, offline self-test and setup repair.
- [App navigation](app-navigation.md): workbench, robots/assets, runs, examples and help.
- [Shared data standard](data-standard.md): project ownership, artifact boundaries, compatibility and deployment-independent identities.
- [Data formats and storage](data-formats.md): component schemas, where files belong, how discovery works and direct RoboPolicy package import.
- [Native simulator backends](simulator-backends.md): simulator selection, isolated setup, native task catalogs and optional RaiSim2 SDK.
- [Robot and asset library](simulation-library.md): native scenes, objects and robot choices.
- [Custom environments](custom-environments.md): Panda as one reusable environment, configuration import, native contracts and headless graph execution.
- [Policy and data loop](policy-data-loop.md): checkpoint import, the working xArm6 pairing, replay evidence, curation, LeRobot export and retesting.
- [Pretrained CPU Panda policies](trained-panda.md): released TQC pushing and pick-and-place, native simulation, recordings and qualification.
- [Goals](goal-nodes.md): editable instructions and policy behavior.
- [Evaluation suites](evaluation-suites.md): task/policy/seed matrices, coverage, diagnostics and resumption.
- [Models, planners and comparisons](model-workflows.md): recipe requirements, connections and custom policy processes.
- [Local VLA models](vla-playground.md): OpenVLA setup and observation/action conversion.
- [Platform](platform.md): policy protocol, simulator interfaces and collection formats.
- [Simulator integrations](integrations.md): backend installation and CLI examples.
- [Development](development.md): Python/frontend setup, checks and packaging.

The main application is **RoboGoGoGo**, launched with `robogogogo`. Earlier
standalone Panda and Mobile Duo apps have been removed. Historical reports under `validation/` describe the
versions they tested. The retired Mobile Duo engineering, custom physics and prototype hardware
implementation has also been removed. Its documentation, tests, fixtures, scripts
and assets remain as historical material; they do not describe current APIs.

- [Trained ToolHang policy](trained-toolhang.md): native assembly example, full-state input and its exact robot/controller contract.

## Website documentation export

`site.json` selects the public guides and their navigation for the lab website.
Edit the Markdown here; the website imports a pinned, checksummed snapshot with
its source revision. Historical validation reports and retired APIs are not part
of the main documentation export.
