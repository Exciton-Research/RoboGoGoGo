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
    return copy.deepcopy(next(t["graph"] for t in templates() if t["id"] == "vla"))


@pytest.mark.parametrize("text", ["", "  ", 123, "a" * 1001])
def test_invalid_goal_rejects_before_any_download(text):
    graph = vla_graph()
    next(n for n in graph["nodes"] if n["type"] == "goal")["parameters"]["text"] = text
    with pytest.raises(ValueError, match="goal"):
        validate_graph(graph)


def test_legacy_workflows_keep_optional_native_instruction():
    graph = vla_graph()
    graph["nodes"] = [n for n in graph["nodes"] if n["type"] != "goal"]
    graph["edges"] = [e for e in graph["edges"] if e["source"] != "goal"]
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
  response={'id':r['id'],'action':[0]*len(spec['action_names'])}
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
    graph["nodes"][0]["parameters"]["preset"] = "pendulum"
    next(n for n in graph["nodes"] if n["type"] == "rollout")["parameters"]["steps"] = 2
    graph["nodes"].append(
        dict(
            id="my-goal",
            type="goal",
            position=dict(x=0, y=500),
            parameters=dict(text=goal),
        )
    )
    graph["edges"].append(
        dict(
            id="goal-policy",
            source="my-goal",
            target="policy",
            source_port="goal",
            target_port="goal",
        )
    )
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
