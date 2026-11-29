# Command execution library

`robogogogo.runtime.execution.CommandExecutor` provides ownership leases,
watchdogs, stop, reset and takeover for a deterministic command backend. The
standalone prototype console and its HTTP routes have been removed.

The library is retained for integration work. `robogogogo.robot.test_execution`
provides an explicit test backend; this does not connect physical actuators.

Create a `CommandExecutor` with a compatible backend and call `start()` to run
its supervisor. `arm()` grants an ownership token against the expected epoch.
`heartbeat()` renews the lease. `submit()` validates the token, command sequence,
observation sequence and coordinated goal. `snapshot()` reports status.
`stop()` and `reset()` control the test lifecycle; `close()` releases resources.

See `tests/test_execution.py` for deterministic examples and failure cases.
These command contracts remain separate from the workbench's native simulator
policy action vectors. Physical execution requires a separately qualified adapter.
