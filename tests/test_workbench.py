"""Backend-independent correctness of collection, policy boundaries, and failures."""

import io
import json
import subprocess
import sys
import time
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from robogogogo.workbench.contracts import EnvironmentSpec, Observation, StepResult, TaskConfig
from robogogogo.workbench.episodes import Episode, EpisodeWriter
from robogogogo.workbench.policies import ProcessPolicy
from robogogogo.workbench.runner import run_suite


def spec(dimensions=3, *, cameras=True):
    return EnvironmentSpec(
        TaskConfig(
            "test", "move", "Move to the target.", robots=(f"robot-{dimensions}",), max_steps=3
        ),
        "1",
        tuple(f"state{i}" for i in range(dimensions + 1)),
        tuple(f"joint{i}" for i in range(dimensions)),
        (-1.0,) * dimensions,
        (1.0,) * dimensions,
        {"representation": "joint velocity", "units": "rad/s"},
        {"head/left": (8, 12, 3)} if cameras else {},
    )


def observation(contract, index):
    return Observation(
        np.full(len(contract.state_names), index, np.float32),
        {
            key: np.full(shape, index * 40, np.uint8)
            for key, shape in contract.camera_shapes.items()
        },
        index / contract.config.control_hz,
    )


def write_episode(directory, contract=None, *, name="episode.zip", seed=4):
    contract = contract or spec()
    writer = EpisodeWriter(
        directory, contract, observation(contract, 0), seed=seed, policy={"name": "test"}
    )
    try:
        for index in range(3):
            result = StepResult(
                observation(contract, index + 1), float(index), index == 2, False, index == 2
            )
            writer.append(np.full(len(contract.action_names), index / 4), result)
        writer.save(directory / name, end_reason="terminated")
    finally:
        writer.close()
    return directory / name


@pytest.mark.parametrize("dimensions", [1, 6, 7, 14, 22])
def test_archive_preserves_variable_robot_dimensions_and_transition_alignment(tmp_path, dimensions):
    contract = spec(dimensions)
    episode = Episode(write_episode(tmp_path, contract))
    assert episode.spec == contract
    assert episode.data["state"].shape == (4, dimensions + 1)
    assert episode.data["action"].shape == (3, dimensions)
    assert episode.images(3)["head/left"].shape == (8, 12, 3)
    assert episode.images(3)["head/left"][0, 0, 0] == 120
    assert episode.summary()["success"] is True
    np.testing.assert_array_equal(episode.data["state"][:, 0], [0, 1, 2, 3])
    np.testing.assert_allclose(episode.data["action"][:, 0], [0, 0.25, 0.5])


def test_core_import_does_not_load_simulators_or_model_frameworks():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import robogogogo.workbench; "
            "import robogogogo.workbench.backends; "
            "assert not {'jax','torch','mujoco','robosuite','gymnasium'} & sys.modules.keys()",
        ],
        check=True,
        timeout=15,
    )


@pytest.mark.parametrize("action", [[0, 0], [0, 0, 2], [0, 0, float("nan")]])
def test_actions_are_rejected_before_execution(action):
    with pytest.raises(ValueError, match="bounds and dimensions"):
        spec().validate_action(action)


def test_writer_rejects_misaligned_observations_and_steps_after_done(tmp_path):
    contract = spec()
    writer = EpisodeWriter(tmp_path, contract, observation(contract, 0), seed=1, policy={})
    try:
        with pytest.raises(ValueError, match="timestamps"):
            writer.append(np.zeros(3), StepResult(observation(contract, 2), 0, False, False, None))
        writer.append(np.zeros(3), StepResult(observation(contract, 1), 0, True, False, None))
        with pytest.raises(ValueError, match="ended"):
            writer.append(np.zeros(3), StepResult(observation(contract, 2), 0, False, False, None))
    finally:
        writer.close()


def test_archive_validation_catches_time_corruption(tmp_path):
    original = write_episode(tmp_path)
    with zipfile.ZipFile(original) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    with np.load(io.BytesIO(members["trajectory.npz"]), allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    arrays["timestamp"][2] += 0.01
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    members["trajectory.npz"] = stream.getvalue()
    modified = tmp_path / "corrupt.zip"
    with zipfile.ZipFile(modified, "w") as archive:
        for name, value in members.items():
            archive.writestr(name, value)
    with pytest.raises(ValueError, match="timestamps"):
        Episode(modified)


def test_cli_frame_inspection_keeps_observation_and_outgoing_action_aligned(tmp_path, capsys):
    from robogogogo.workbench.__main__ import main

    path = write_episode(tmp_path)
    assert main(["inspect", str(path), "--frame", "1"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["frame"]["state"]["state0"] == 1
    assert result["frame"]["action"] == [0.25, 0.25, 0.25]
    assert main(["inspect", str(path), "--frame", "4"]) == 2


class TestEnvironment:
    __test__ = False

    def __init__(self, config):
        self.spec = replace(spec(cameras=False), config=config)
        self.steps = 0
        self.closed = False

    def reset(self, seed):
        if seed == 99:
            raise RuntimeError("reset failure")
        return observation(self.spec, 0)

    def step(self, action):
        self.steps += 1
        return StepResult(observation(self.spec, self.steps), 100.0, False, False, None)

    def close(self):
        self.closed = True


def test_batch_unknown_success_is_not_inferred_from_high_reward_and_errors_are_visible(
    tmp_path, monkeypatch
):
    environments = []

    def make(config):
        env = TestEnvironment(config)
        environments.append(env)
        return env

    monkeypatch.setattr("robogogogo.workbench.runner.make_environment", make)
    output = tmp_path / "run"
    report = run_suite([spec().config], [1, 99], output, policy="zero")
    assert report["completed"] == 1 and report["errors"] == 1
    assert report["success_rate"] is None and report["success_denominator"] == 0
    assert report["episodes"][0]["success"] is None
    assert report["episodes"][0]["total_reward"] == 300
    assert "reset failure" in report["episodes"][1]["error"]
    assert all(env.closed for env in environments)
    episode = Episode(output / report["episodes"][0]["episode"])
    assert episode.data["truncated"][-1]
    assert episode.summary()["success"] is None
    with pytest.raises(FileExistsError):
        run_suite([spec().config], [1], output)


def test_external_model_process_acknowledges_contract_and_returns_variable_action():
    example = Path(__file__).parents[1] / "examples/workbench/zero_policy.py"
    contract = spec(14)
    policy = ProcessPolicy([sys.executable, "-u", str(example)], contract, seed=8, timeout=5)
    try:
        result = policy.act(observation(contract, 0), instruction=contract.config.instruction)
        np.testing.assert_array_equal(result, np.zeros(14))
    finally:
        policy.close()
    assert policy.process.poll() is not None


def test_external_model_timeout_terminates_its_process():
    command = [sys.executable, "-u", "-c", "import time; time.sleep(10)"]
    with pytest.raises(RuntimeError, match="timeout"):
        ProcessPolicy(command, spec(), seed=0, timeout=0.1)


def test_policy_timeout_also_bounds_sending_images_to_an_unresponsive_model():
    code = "import sys,json,time; r=json.loads(sys.stdin.readline()); print(json.dumps({'id':r['id'],'ready':True}),flush=True); time.sleep(10)"
    contract = replace(spec(), camera_shapes={"head": (256, 256, 3)})
    process = ProcessPolicy([sys.executable, "-u", "-c", code], contract, seed=0, timeout=30)
    # Bound the blocked request, independently of interpreter startup latency.
    process.timeout = 0.2
    image = np.random.default_rng(42).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    current = replace(observation(contract, 0), images={"head": image})
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="timeout"):
            process.act(current, instruction="Move.")
    finally:
        process.close()
    assert time.monotonic() - started < 3


def test_model_process_provenance_is_not_mislabeled_as_a_random_baseline(tmp_path, monkeypatch):
    monkeypatch.setattr("robogogogo.workbench.runner.make_environment", TestEnvironment)
    command = [
        sys.executable,
        "-u",
        str(Path(__file__).parents[1] / "examples/workbench/zero_policy.py"),
    ]
    report = run_suite([spec().config], [1], tmp_path / "run", policy_command=command)
    assert report["policy"] == "process" and report["errors"] == 0
    episode = Episode(tmp_path / "run" / report["episodes"][0]["episode"])
    assert episode.manifest["policy"] == {"name": "process", "command": command, "runtime": {}}


def test_intermediate_success_does_not_replace_the_final_task_outcome(tmp_path, monkeypatch):
    class TransientSuccess(TestEnvironment):
        def step(self, action):
            result = super().step(action)
            return replace(result, success=self.steps < 3)

    monkeypatch.setattr("robogogogo.workbench.runner.make_environment", TransientSuccess)
    report = run_suite([spec().config], [1], tmp_path / "run", policy="zero")
    assert report["success_rate"] == 0
    episode = Episode(tmp_path / "run" / report["episodes"][0]["episode"])
    assert episode.data["success"][0] and not episode.summary()["success"]


def test_backend_timing_is_checked_without_recording(tmp_path, monkeypatch):
    class BadClock(TestEnvironment):
        def step(self, action):
            result = super().step(action)
            return replace(result, observation=replace(result.observation, timestamp=0))

    monkeypatch.setattr("robogogogo.workbench.runner.make_environment", BadClock)
    report = run_suite([spec().config], [1], tmp_path / "run", policy="zero", record=False)
    assert report["errors"] == 1
    assert "control rate" in report["episodes"][0]["error"]


def test_external_model_rejects_stale_response_ids():
    code = "import sys,json; json.loads(sys.stdin.readline()); print(json.dumps({'id':999,'ready':True}),flush=True)"
    with pytest.raises(ValueError, match="response ID"):
        ProcessPolicy([sys.executable, "-u", "-c", code], spec(), seed=0, timeout=5)


def test_config_roundtrip_and_invalid_camera_or_robot_lists():
    config = spec().config
    assert TaskConfig.from_dict(json.loads(json.dumps(config.to_dict()))) == config
    with pytest.raises(ValueError, match="list"):
        TaskConfig.from_dict({**config.to_dict(), "robots": "UR5e"})
    with pytest.raises(ValueError, match="distinct"):
        replace(config, cameras=("head", "head"))


def test_offline_report_retains_frames_and_escapes_embedded_instruction(tmp_path, monkeypatch):
    from robogogogo.workbench.report import create_report

    monkeypatch.setattr("robogogogo.workbench.runner.make_environment", TestEnvironment)
    config = replace(spec().config, instruction="Move </script><script>unsafe()</script>")
    output = tmp_path / "run"
    run_suite([config], [1], output, policy="zero")
    report = tmp_path / "report.html"
    create_report(output, report, camera_samples=2)
    html = report.read_text()
    assert "</script><script>unsafe()" not in html
    assert "\\u003c/script>" in html
    start = html.index('id="run-data" type="application/json">') + len(
        'id="run-data" type="application/json">'
    )
    embedded = json.loads(html[start : html.index("</script>", start)])
    assert embedded["episodes"][0]["evaluation_scope"]["purpose"] == "baseline"
    assert len(embedded["episodes"][0]["states"]) == 4
    assert len(embedded["episodes"][0]["samples"]) == 2
    with pytest.raises(FileExistsError):
        create_report(output, report)


def test_gym_adapter_preserves_native_actions_and_unknown_success():
    pytest.importorskip("gymnasium")
    from robogogogo.workbench.backends import make_environment

    config = TaskConfig(
        "gymnasium",
        "Pendulum-v1",
        "Balance the pendulum.",
        max_steps=2,
        kwargs={"action_semantics": {"representation": "motor torque", "units": ["N m"]}},
    )
    env = make_environment(config)
    try:
        first = env.reset(23)
        repeated = env.reset(23)
        np.testing.assert_array_equal(first.state, repeated.state)
        assert len(env.spec.action_names) == 1
        result = env.step([0])
        assert result.success is None and not result.terminated
        assert env.step([0]).truncated
        with pytest.raises(RuntimeError, match="Reset"):
            env.step([0])
    finally:
        env.close()
    wrong_rate = make_environment(replace(config, control_hz=10))
    try:
        with pytest.raises(ValueError, match="native Gym timestep"):
            wrong_rate.reset(23)
    finally:
        wrong_rate.close()


def test_environment_plugins_use_the_same_contract_and_cannot_shadow_builtins(monkeypatch):
    from types import SimpleNamespace

    from robogogogo.workbench import backends

    entry = SimpleNamespace(name="custom", load=lambda: TestEnvironment)
    monkeypatch.setattr(backends.metadata, "entry_points", lambda **kwargs: [entry])
    config = replace(spec().config, backend="custom")
    assert backends.providers()["custom"]["kind"] == "plugin"
    environment = backends.make_environment(config)
    assert environment.spec.config == config
    entry.name = "robosuite"
    with pytest.raises(ValueError, match="shadows"):
        backends.providers()
