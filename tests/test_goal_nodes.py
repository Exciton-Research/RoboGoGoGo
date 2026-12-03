"""Goal routing preserves model language, recordings and native success semantics."""

import copy
import json
import sys

import pytest

from robogogogo.workbench.episodes import Episode
from robogogogo.workbench.policies import recorded_instruction
from robogogogo.workbench.workflows.graph import templates, validate_graph
from robogogogo.workbench.workflows.jobs import JobManager


def vla_graph():
    graph = copy.deepcopy(next(t["graph"] for t in templates() if t["id"] == "vla"))
    next(n for n in graph["nodes"] if n["type"] == "goal")["parameters"]["text"] = "Move the bowl."
    return graph


@pytest.mark.parametrize("text", ["", "  ", 123, "a" * 1001])
def test_invalid_goal_rejects_before_any_download(text):
    graph = vla_graph()
    next(n for n in graph["nodes"] if n["type"] == "goal")["parameters"]["text"] = text
    with pytest.raises(ValueError, match="goal"):
        validate_graph(graph)


def test_all_default_workflows_have_a_prefilled_goal_connected_to_live_policies():
    for template in templates():
        graph = template["graph"]
        goal = next(node for node in graph["nodes"] if node["type"] == "goal")
        assert goal["parameters"]["text"].strip()
        for policy in (n for n in graph["nodes"] if n["type"] in ("policy", "adapter")):
            assert any(
                e["source"] == goal["id"]
                and e["target"] == policy["id"]
                and e["target_port"] == "goal"
                for e in graph["edges"]
            )
        validate_graph(graph)


def test_goal_output_is_typed_and_cannot_replace_a_model():
    graph = vla_graph()
    edge = next(e for e in graph["edges"] if e["source"] == "goal")
    edge["target_port"] = "model"
    with pytest.raises(ValueError, match="Incompatible"):
        validate_graph(graph)


def test_instruction_reaches_a_real_policy_process_and_native_check_is_preserved(
    tmp_path, monkeypatch
):
    from test_workbench import TestEnvironment, spec

    from robogogogo.workbench.runner import run_suite

    goal = "Put the mug on the tray — carefully."
    program = """import sys,json
spec=None
for line in sys.stdin:
 r=json.loads(line)
 if r['type']=='reset':
  spec=r['environment'];response={'id':r['id'],'ready':True,'metadata':{'family':'test-policy'}}
 else:
  assert r['instruction']==GOAL
  response={'id':r['id'],'action':[0]*len(spec['action_names']),'diagnostics':{'language_input':{'instruction':r['instruction'],'token_sha256':'f'*64,'token_count':9}}}
 print(json.dumps(response),flush=True)
""".replace("GOAL", repr(goal))
    monkeypatch.setattr("robogogogo.workbench.runner.make_environment", TestEnvironment)
    output = tmp_path / "run"
    report = run_suite(
        [spec().config],
        [1],
        output,
        policy_command=[sys.executable, "-u", "-c", program],
        policy_instruction="  " + goal + "  ",
        live_output=output / "live.json",
    )
    assert report["errors"] == 0
    episode = Episode(output / report["episodes"][0]["episode"])
    assert recorded_instruction(episode) == goal
    assert episode.spec.config.instruction == spec().config.instruction
    assert episode.summary()["success"] is None
    metadata = episode.manifest["policy"]["runtime"]
    assert metadata["family"] == "test-policy"
    assert metadata["native_task_instruction"] == spec().config.instruction
    assert metadata["language_input"]["instruction"] == goal
    assert metadata["language_input"]["token_sha256"] == "f" * 64
    scene = json.loads((output / "live.json").read_text())
    assert scene["policy"]["effective_instruction"] == goal
    assert scene["instruction"] == spec().config.instruction
    from robogogogo.workbench.report import create_report

    create_report(output, tmp_path / "report.html")
    html = (tmp_path / "report.html").read_text()
    start = html.index('id="run-data" type="application/json">') + len(
        'id="run-data" type="application/json">'
    )
    embedded = json.loads(html[start : html.index("</script>", start)])
    assert embedded["episodes"][0]["instruction"] == goal
    assert embedded["episodes"][0]["native_instruction"] == spec().config.instruction


@pytest.mark.parametrize("goal", ["Keep the pendulum upright.", "--help"])
def test_goal_node_routes_through_native_workflow_to_recording(tmp_path, monkeypatch, goal):
    pytest.importorskip("gymnasium")
    from test_visual_workflows import wait

    graph = copy.deepcopy(next(t["graph"] for t in templates() if t["id"] == "policy"))
    graph["nodes"][0]["parameters"] = {
        "config": {
            "backend": "gymnasium",
            "task": "Pendulum-v1",
            "instruction": "Balance the pendulum upright.",
            "kwargs": {"action_semantics": {"representation": "motor torque", "units": ["N m"]}},
        }
    }
    next(n for n in graph["nodes"] if n["type"] == "rollout")["parameters"]["steps"] = 2
    next(n for n in graph["nodes"] if n["type"] == "goal")["parameters"]["text"] = goal
    manager = JobManager(tmp_path / "jobs")
    monkeypatch.setattr(manager, "_ensure_runtime", lambda *a: None)
    monkeypatch.setattr(manager, "python", lambda *a: sys.executable)
    try:
        job = wait(manager, manager.submit(graph)["id"])
        assert job["status"] == "succeeded", job
        artifacts = job["nodes"]["simulate"]["artifacts"]
        episode = Episode(
            manager.root / job["id"] / next(a["path"] for a in artifacts if a["kind"] == "episode")
        )
        assert recorded_instruction(episode) == goal
        assert episode.spec.config.instruction == "Balance the pendulum upright."
    finally:
        manager.close()


def test_legacy_workflows_without_goal_nodes_still_validate():
    for template in templates():
        graph = template["graph"]
        if any(node["type"] == "planner" for node in graph["nodes"]):
            continue  # New planner workflows require an explicit root goal.
        goals = {n["id"] for n in graph["nodes"] if n["type"] == "goal"}
        graph["nodes"] = [n for n in graph["nodes"] if n["id"] not in goals]
        graph["edges"] = [e for e in graph["edges"] if e["source"] not in goals]
        validate_graph(graph)


@pytest.mark.parametrize("custom", [False, True])
def test_libero_native_success_only_ends_matching_goal_trials(tmp_path, custom):
    from dataclasses import replace
    from types import SimpleNamespace

    import numpy as np
    from test_workbench import observation, spec

    from robogogogo.workbench.episodes import EpisodeWriter
    from robogogogo.workbench.libero_backend import LiberoEnvironment

    contract = spec(cameras=False)
    config = replace(contract.config, backend="libero", robots=("Panda",))
    env = LiberoEnvironment(config)
    env.spec = replace(contract, config=config)
    env.ended = False
    # LIBERO returns done=True as soon as its original BDDL criterion is met.
    env.env = SimpleNamespace(step=lambda action: (None, 1, True, {}), check_success=lambda: True)
    env._observation = lambda raw: observation(env.spec, env.steps)
    env.configure_episode_goal("Pick up the plate." if custom else "  MOVE to the TARGET. ")
    writer = EpisodeWriter(
        tmp_path, env.spec, observation(env.spec, 0), seed=0, policy={"name": "test"}
    )
    try:
        for index in range(config.max_steps):
            result = env.step(np.zeros(len(env.spec.action_names)))
            writer.append(np.zeros(len(env.spec.action_names)), result)
            assert result.success is True  # Raw benchmark evidence is retained.
            if result.terminated or result.truncated:
                break
        assert index + 1 == (config.max_steps if custom else 1)
        assert result.terminated is (not custom)
        assert result.truncated is custom
        writer.save(tmp_path / "episode.zip", end_reason="test")
        episode = Episode(tmp_path / "episode.zip")
        assert episode.spec.task_metadata["terminate_on_native_success"] is (not custom)
        with pytest.raises(RuntimeError, match="Reset"):
            env.step(np.zeros(len(env.spec.action_names)))
    finally:
        writer.close()


def test_runner_configures_backend_episode_goal_before_policy_and_recording(tmp_path, monkeypatch):
    from dataclasses import replace

    from test_workbench import TestEnvironment, spec

    from robogogogo.workbench.runner import run_suite

    goal = "Pick up the plate."

    class GoalEnvironment(TestEnvironment):
        def configure_episode_goal(self, instruction):
            assert instruction == goal
            self.spec = replace(self.spec, task_metadata={"terminate_on_native_success": False})

    monkeypatch.setattr("robogogogo.workbench.runner.make_environment", GoalEnvironment)
    result = run_suite(
        [spec().config], [0], tmp_path / "run", policy="zero", policy_instruction=goal
    )
    assert result["errors"] == 0
    episode = Episode(tmp_path / "run" / result["episodes"][0]["episode"])
    assert episode.spec.task_metadata["terminate_on_native_success"] is False
    assert recorded_instruction(episode) == goal
