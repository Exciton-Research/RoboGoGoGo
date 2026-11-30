# robogogogo-sdk

Versioned data contracts and verification for portable robotics packages.
This distribution has no dependency on the application, simulators or model
frameworks. Install it independently with `pip install .` from this directory.

`verify_package(path)` verifies a complete package. `manifest_schema()` returns
the JSON Schema for editors and external tooling. Content packages contain data;
executable runtime adapters are independently installed Python distributions.

See the platform's `docs/package-standard.md` for the local migration plan.
