# Contributing

Start with the [README](README.md), [workflow guide](docs/visual-workflows.md)
and [development guide](docs/development.md).

Changes should support general robot simulation, policy evaluation, reusable data
collection and their shared workflow interface. Keep robot, task, simulator,
policy and dataset contracts explicit. Document which native combinations have
been verified and distinguish scripted checks from learned policy results.

For bugs, include the triggering command or UI action, expected/actual behavior,
platform, versions and a minimal reproduction. Remove credentials, private paths
and personal data before attaching logs or recordings.

For changes, create a local environment with `pip install -e '.[dev]'`, run the
relevant checks in the development guide, and update documentation when behavior
or commands change. Frontend changes also require rebuilding the tracked UI
archive. Dependency changes require reviewing the lockfile and regenerating
third-party notices.

Do not commit recordings, model checkpoints, downloaded assets, credentials or
local environments. Follow the [security policy](SECURITY.md) for vulnerabilities.
Do not add GitHub Actions workflows.

The project's original work is licensed under [Apache-2.0](LICENSE).
Contributions are provided under that license as described in its contribution
terms. Preserve third-party attribution and licenses; see
[the notices](THIRD_PARTY_NOTICES.md).

### GUI regression checks

Start the workbench, then run `npm run test:gui --prefix studio`. The checks use
Playwright browser fixtures to exercise comparison loading/retry, connection
settings, selected runs, replay races and simulation defaults. They do not call
cloud providers or launch learned policies. Set `ROBOGOGOGO_GUI_BASE_URL` when
using a port other than 8765, and `PLAYWRIGHT_CHROMIUM_EXECUTABLE` to use an
existing browser. Otherwise install a local browser with
`npx playwright install chromium` from `studio`.

For dependency bundles, run `node studio/tests/bundles.browser.mjs` against a
disposable workbench, setting `ROBOGOGOGO_GUI_BASE_URL` and
`ROBOGOGOGO_TEST_BUNDLE` to an exported `example/pendulum-workflow` dependency
bundle. It checks one-step import, unique components, dependency export download,
the composed graph and preserved package lock without starting physics.
