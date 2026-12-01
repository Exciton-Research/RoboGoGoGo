# robogogogo-sdk

Versioned data contracts and verification for portable robotics packages.
This distribution has no dependency on the application, simulators or model
frameworks. Install it independently with `pip install .` from this directory.

`verify_package(path)` verifies a complete package. `manifest_schema()` returns
the JSON Schema for editors and external tooling. Content packages contain data;
executable runtime adapters are independently installed Python distributions.

Version 0.2 adds independent model-release authoring:

```python
from robogogogo_sdk.builders import from_release

from_release(
    "models/lift", "packages/lift", identity="example/lift",
    package_version="0.1.0", evaluation=True,
)
```

This verifies a data-only robopolicy release, copies only its declared inventory
and preserves its model card, license and evidence. The native adapter currently
supports robomimic 0.5.0 / robosuite 1.5.1 / MuJoCo 3.3.7. Unsupported bindings fail
before writing an output package. New outputs are published atomically after
verification; existing releases and package directories are never overwritten.

The default `workflow` kind includes one 400-step demonstration. `evaluation=True`
uses the recorded simulation seeds and step cap (at most 32 distinct seeds below
2^32, matching the local workbench). `kind="environment"` and `kind="policy"`
create reusable components. Evaluation applies only to complete workflows.
Packages require robogogogo 0.20.0+; paths resolve when installed on the executing
machine. No simulator, application, torch or robopolicy import is needed to author
or verify them. Creating a package does not add benchmark evidence.

See the platform's `docs/package-standard.md` for the local migration plan.

Version 0.3 adds `entry_schema(kind)` for all five package kinds and validates
entries during `verify_package()`. These are structural schemas; the application
still validates graph ports, native adapters and model contracts. `data_formats()`
returns the common format/storage/import catalog used by both CLIs and Help.

```python
from robogogogo_sdk import entry_schema, data_formats
from robogogogo_sdk.archives import export_package

schema = entry_schema("pipeline")
export_package("packages/lift", "exports/lift.zip")
```

ZIP export inventories only verified declared files, preserves the manifest and
never overwrites its output. Dependencies remain separate packages. See
[the format and storage guide](../../docs/data-formats.md) and
[all five examples](../../examples/packages/README.md).
