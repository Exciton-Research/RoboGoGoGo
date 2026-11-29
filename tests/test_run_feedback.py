"""Honest feedback for quiet workers and native simulation progress."""

import json
import sys

import numpy as np

from robogogogo.workbench.live import ScenePublisher
from robogogogo.workbench.runner import run_suite
from robogogogo.workbench.workflows.graph import templates
from robogogogo.workbench.workflows.jobs import JobManager


def test_quiet_worker_heartbeats_and_real_step_progress(tmp_path, monkeypatch):
    from test_visual_workflows import wait

    import robogogogo.workbench.workflows.jobs as jobs

    monkeypatch.setattr(jobs, "COMMAND_POLL_SECONDS", 0.03)
    monkeypatch.setattr(jobs, "HEARTBEAT_SECONDS", 0.05)
    manager = JobManager(tmp_path / "jobs")
    original = manager._execute
    program = """import json,sys,time
from pathlib import Path
p=Path(sys.argv[1]);p.parent.mkdir(parents=True)
for step in [1,2]:
 p.write_text(json.dumps({'phase':'running' if step==1 else 'complete','step':step,'max_steps':2,'seed':0,'simulation_time':step/20,'images':{'head':'large camera data'}}))
 time.sleep(.2)
"""

    def execute(identity, node, inputs, folder):
        if node["type"] == "sample":
            manager._command(
                identity,
                node["id"],
                [sys.executable, "-c", program, str(folder / "run/live.json")],
                "Initializing a quiet simulator",
            )
            # The sample executor creates its own immutable run directory.
            (folder / "run/live.json").unlink()
            (folder / "run").rmdir()
        return original(identity, node, inputs, folder)

    monkeypatch.setattr(manager, "_execute", execute)
    try:
        job = wait(manager, manager.submit(templates()[0]["graph"])["id"])
        assert job["status"] == "succeeded"
        value = job["nodes"]["sample"]
        assert value["progress"]["step"] == 2 and value["progress"]["phase"] == "complete"
        assert "images" not in value["progress"]
        assert value["heartbeat_at"] >= value["phase_started_at"] >= value["started_at"]
        log = (manager.root / job["id"] / "run.log").read_text()
        assert "Process still running" in log and "Initializing a quiet simulator" in log
    finally:
        manager.close()


def test_runner_reports_real_steps_to_stderr_without_polluting_json_stdout(
    tmp_path, monkeypatch, capsys
):
    from test_workbench import TestEnvironment, spec

    monkeypatch.setattr("robogogogo.workbench.runner.make_environment", TestEnvironment)
    result = run_suite([spec().config], [0], tmp_path / "run", policy="zero")
    captured = capsys.readouterr()
    assert result["errors"] == 0 and captured.out == ""
    assert "creating environment" in captured.err
    assert "Loading policy" in captured.err
    assert "Step 1/3" in captured.err and "Step 3/3" in captured.err
    assert "Finished" in captured.err


def test_small_motion_feedback_counts_steps_and_resets_after_motion(tmp_path, monkeypatch):
    from test_workbench import observation, spec

    contract = spec(7)
    publisher = ScenePublisher(tmp_path / "live.json")
    monkeypatch.setattr("robogogogo.workbench.live.time.monotonic", lambda: 1.0)
    action = np.zeros(7)
    action[-1] = -1  # Gripper commands do not count as arm motion.

    def publish(step, *, force=False):
        publisher.publish(
            contract,
            observation(contract, step),
            phase="running",
            step=step,
            action=action,
            policy={"family": "openvla"},
            force=force,
        )
        return json.loads(publisher.path.read_text())["small_motion_steps"]

    assert publish(1) == 1
    for step in range(2, 20):
        publish(step)
    assert publish(20, force=True) == 20  # Includes throttled camera frames.
    action[0] = 0.1
    assert publish(21, force=True) == 0
    action[0] = 0
    assert publish(22, force=True) == 1
    assert publish(0, force=True) == 0  # A fresh episode clears the count.
