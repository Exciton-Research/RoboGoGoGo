# Independent Pendulum environment adapter

A separately packaged environment entry point using the Gymnasium bridge.
Registering this distribution makes `example-pendulum` available in workflow task
JSON and Settings → Integrations without editing core presets.

Follow the [adapter development guide](../../../docs/adapter-development.md) for
installation, conformance checking, native workflow execution and current runtime
boundaries. `task.json` declares motor torque in N m at 20 Hz. `workflow.json`
records four native transitions using a zero-action baseline; it does not train a
balancing policy and does not define task success.

The example code is [Apache-2.0 licensed](LICENSE).
