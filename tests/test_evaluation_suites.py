"""Coverage, interrupted evaluations and execution errors must remain auditable."""

import copy
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from robogogogo.workbench.evaluation_run import run_evaluation
from robogogogo.workbench.workflows.api import create_app
from robogogogo.workbench.workflows.evaluations import (
    EvaluationManager,
    diagnose_failure,
    outcome_counts,
    plan_evaluation,
)
from robogogogo.workbench.workflows.graph import templates
from robogogogo.workbench.workflows.jobs import JobManager, QueueFull


def definition():
    return dict(
        schema="robogogogo-evaluation-v1",
        name="Coverage test",
        seeds=[0, 1],
        steps=400,
        environments=[
            dict(
                id="pendulum",
                parameters={
                    "config": {
                        "backend": "gymnasium",
                        "task": "Pendulum-v1",
                        "instruction": "Controlled numerical fixture.",
                        "kwargs": {
                            "action_semantics": {"representation": "motor torque", "units": ["N m"]}
                        },
                    }
                },
            )
        ],
        policies=[dict(id="motion", template="policy"), dict(id="zero", graph=zero_graph())],
    )


def zero_graph():
    graph = copy.deepcopy(next(t["graph"] for t in templates() if t["id"] == "policy"))
    next(n for n in graph["nodes"] if n["type"] == "policy")["parameters"]["kind"] = "zero"
    return graph


def wait_until(callback):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        result = callback()
        if result:
            return result
        time.sleep(0.01)
    pytest.fail("Evaluation did not reach its expected state")


def finished(evaluations, identity):
    value = evaluations.get(identity)
    return value if value["status"] == "completed" else None


def complete(jobs, identity, graph, order):
    task = next(n for n in graph["nodes"] if n["type"] == "task")["parameters"]["config"]
    rollout = next(n for n in graph["nodes"] if n["type"] == "rollout")
    folder = jobs.root / identity / rollout["id"] / "run"
    folder.mkdir(parents=True)
    summary = dict(
        tasks=[task],
        policy="motion",
        seeds=rollout["parameters"]["seeds"],
        episodes=[
            dict(seed=s, steps=400, error=None, success=s == 0)
            for s in rollout["parameters"]["seeds"]
        ],
    )
    (folder / "summary.json").write_text(json.dumps(summary))
    with jobs.lock:
        jobs.jobs[identity]["status"] = "succeeded"
        jobs._save(jobs.jobs[identity])


def test_preflight_validates_every_pairing_without_creating_a_runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "robogogogo.workbench.evaluation_run.JobManager",
        lambda *a, **kw: pytest.fail("No setup in check mode"),
    )
    padded = {**definition(), "name": "  Coverage test  "}
    result = run_evaluation(padded, workspace=tmp_path / "unused", check=True)
    assert all(cell["graph"]["name"].startswith("Coverage test ·") for cell in result["cells"])
    assert result["expected_trials"] == 4 and not (tmp_path / "unused").exists()
    assert plan_evaluation(result["specification"])["sha256"] == result["sha256"]
    spec = definition()
    spec["policies"] = [dict(id="openvla", template="vla")]
    with pytest.raises(ValueError, match="openvla / pendulum.*requires LIBERO"):
        plan_evaluation(spec)
    spec = definition()
    spec["policies"] = [dict(id="demo", template="sample")]
    with pytest.raises(ValueError, match="Recorded"):
        plan_evaluation(spec)


@pytest.mark.parametrize(
    "change",
    [
        dict(seeds=[0, 0]),
        dict(seeds=[True]),
        dict(steps=0),
        dict(environments=[]),
        dict(policies=[{"id": "bad/name", "template": "policy"}]),
    ],
)
def test_invalid_coverage_is_rejected(change):
    with pytest.raises(ValueError):
        plan_evaluation({**definition(), **change})


def test_job_submission_is_idempotent_but_rejects_a_different_graph(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(JobManager, "_run", lambda self, *args: calls.append(args[0]))
    jobs = JobManager(tmp_path / "jobs")
    graph = next(t["graph"] for t in templates() if t["id"] == "sample")
    try:
        first = jobs.submit(graph, identity="a" * 32)
        second = jobs.submit(graph, identity="a" * 32)
        assert first["id"] == second["id"] and len(jobs.list()) == 1
        with pytest.raises(ValueError, match="another workflow"):
            jobs.submit({**graph, "name": "Changed"}, identity="a" * 32)
        wait_until(lambda: len(calls) == 1)
    finally:
        jobs.close()


def test_matrix_results_retain_scheduled_coverage_and_source_hashes(tmp_path, monkeypatch):
    monkeypatch.setattr(JobManager, "_run", complete)
    jobs = JobManager(tmp_path / "jobs")
    evaluations = EvaluationManager(jobs)
    try:
        value = evaluations.submit(definition())
        result = wait_until(lambda: finished(evaluations, value["id"]))
        assert result["completed_cases"] == 2
        assert all(
            r["native_success_rate"] == 0.5 and r["expected_trials"] == 2 for r in result["results"]
        )
        assert all(c["summary_sha256"] for c in result["cells"])
        assert all(
            t["evaluation_scope"]["purpose"] == "baseline"
            for c in result["cells"]
            for t in c["trials"]
        )
    finally:
        evaluations.close()
        jobs.close()
    assert (
        outcome_counts(
            [dict(success=True, error=None), dict(success=None, error="CUDA out of memory")], 2
        )["native_success_rate"]
        is None
    )
    assert outcome_counts([], 2)["unknown_or_pending"] == 2


@pytest.mark.parametrize("finished_before_crash", [True, False])
def test_restart_recovers_existing_job_without_duplicate_submission(
    tmp_path, monkeypatch, finished_before_crash
):
    monkeypatch.setattr(JobManager, "_run", complete)
    jobs = JobManager(tmp_path / "jobs")
    evaluations = EvaluationManager(jobs)
    value = evaluations.submit(definition())
    result = wait_until(lambda: finished(evaluations, value["id"]))
    count = len(jobs.list())
    evaluations.close()
    jobs.close()
    path = tmp_path / "evaluations" / value["id"] / "evaluation.json"
    saved = json.loads(path.read_text())
    saved["status"] = "running"
    saved["cells"][0].update(status="running", trials=[], attempts=[])
    path.write_text(json.dumps(saved))
    if not finished_before_crash:
        job_path = tmp_path / "jobs" / saved["cells"][0]["job"] / "job.json"
        interrupted = json.loads(job_path.read_text())
        interrupted["status"] = "running"
        job_path.write_text(json.dumps(interrupted))
    jobs = JobManager(tmp_path / "jobs")
    evaluations = EvaluationManager(jobs)
    try:
        assert evaluations.get(value["id"])["status"] == "interrupted"
        evaluations.resume(value["id"])
        done = wait_until(lambda: finished(evaluations, value["id"]))
        assert len(jobs.list()) == count + (not finished_before_crash)
        assert done["results"] == result["results"]
        if not finished_before_crash:
            assert done["cells"][0]["job"] != saved["cells"][0]["job"]
            assert saved["cells"][0]["job"] in done["cells"][0]["attempts"]
    finally:
        evaluations.close()
        jobs.close()


def test_execution_failure_does_not_become_a_known_task_failure(tmp_path, monkeypatch):
    def fail(jobs, identity, graph, order):
        with jobs.lock:
            jobs.jobs[identity].update(status="failed", error="Model process failed")
            (jobs.root / identity / "run.log").write_text("CUDA out of memory")
            jobs._save(jobs.jobs[identity])

    monkeypatch.setattr(JobManager, "_run", fail)
    jobs = JobManager(tmp_path / "jobs")
    evaluations = EvaluationManager(jobs)
    try:
        value = evaluations.submit(definition())
        result = wait_until(lambda: finished(evaluations, value["id"]))
        assert all(r["errors"] == 2 and r["native_success_rate"] is None for r in result["results"])
        assert all(c["diagnostic"]["category"] == "gpu_memory" for c in result["cells"])
        assert all(row["workflow_errors"] == 1 for row in result["results"])
    finally:
        evaluations.close()
        jobs.close()


def test_cancelled_case_resumes_as_a_new_attempt_and_keeps_old_job(tmp_path, monkeypatch):
    release = threading.Event()
    started = threading.Event()

    def controlled(jobs, identity, graph, order):
        with jobs.lock:
            jobs.jobs[identity]["status"] = "running"
            jobs._save(jobs.jobs[identity])
        started.set()
        while not release.is_set() and identity not in jobs.cancelled:
            time.sleep(0.01)
        if identity in jobs.cancelled:
            with jobs.lock:
                jobs.jobs[identity]["status"] = "cancelled"
                jobs._save(jobs.jobs[identity])
        else:
            complete(jobs, identity, graph, order)

    monkeypatch.setattr(JobManager, "_run", controlled)
    jobs = JobManager(tmp_path / "jobs")
    evaluations = EvaluationManager(jobs)
    value = evaluations.submit(definition())
    assert started.wait(3)
    evaluations.cancel(value["id"])
    evaluations.close()
    cancelled = evaluations.get(value["id"])
    old = cancelled["cells"][0]["job"]
    assert cancelled["status"] == "cancelled"
    assert all(row["native_success_rate"] is None for row in cancelled["results"])
    jobs.close()
    release.set()
    jobs = JobManager(tmp_path / "jobs")
    evaluations = EvaluationManager(jobs)
    try:
        evaluations.resume(value["id"])
        result = wait_until(lambda: finished(evaluations, value["id"]))
        assert result["cells"][0]["job"] != old
        assert old in result["cells"][0]["attempts"]
        assert jobs.get(old)["status"] == "cancelled"
        assert len(jobs.list()) == 3
    finally:
        evaluations.close()
        jobs.close()


def test_api_preflight_does_not_start_jobs_and_unknown_evaluations_are_404(tmp_path):
    with TestClient(create_app(workspace=tmp_path / "jobs")) as client:
        assert (
            client.post("/api/workbench/evaluations/validate", json=definition()).status_code == 200
        )
        assert client.get("/api/workbench/jobs").json() == []
        assert client.get("/api/workbench/evaluations/" + "0" * 32).status_code == 404
        assert (
            client.post(
                "/api/workbench/evaluations/validate",
                content="{",
                headers={"content-type": "application/json"},
            ).status_code
            == 422
        )


def test_diagnostics_describe_integration_problems_not_model_ability():
    assert diagnose_failure("timeout")["category"] == "policy_timeout"
    assert diagnose_failure("No space left on device")["category"] == "storage"
    assert diagnose_failure("Native task not reached")["category"] == "execution"


def test_a_full_workflow_queue_waits_instead_of_failing_every_pairing(tmp_path, monkeypatch):
    monkeypatch.setattr(JobManager, "_run", complete)
    jobs = JobManager(tmp_path / "jobs")
    original = jobs.submit
    submissions = []

    def congested(graph, **kwargs):
        submissions.append(kwargs["identity"])
        if len(submissions) == 1:
            raise QueueFull("Eight workflows are queued")
        return original(graph, **kwargs)

    monkeypatch.setattr(jobs, "submit", congested)
    evaluations = EvaluationManager(jobs)
    try:
        value = evaluations.submit(definition())
        result = wait_until(lambda: finished(evaluations, value["id"]))
        assert submissions[0] == submissions[1]
        assert len(jobs.list()) == 2
        assert all(row["workflow_errors"] == 0 for row in result["results"])
    finally:
        evaluations.close()
        jobs.close()


def test_missing_seed_evidence_keeps_successful_seed_and_marks_coverage_unknown(
    tmp_path, monkeypatch
):
    def missing(jobs, identity, graph, order):
        task = next(n for n in graph["nodes"] if n["type"] == "task")["parameters"]["config"]
        rollout = next(n for n in graph["nodes"] if n["type"] == "rollout")
        folder = jobs.root / identity / rollout["id"] / "run"
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(
            json.dumps(
                dict(tasks=[task], episodes=[dict(seed=0, steps=40, error=None, success=True)])
            )
        )
        with jobs.lock:
            jobs.jobs[identity]["status"] = "succeeded"
            jobs._save(jobs.jobs[identity])

    monkeypatch.setattr(JobManager, "_run", missing)
    jobs = JobManager(tmp_path / "jobs")
    evaluations = EvaluationManager(jobs)
    try:
        value = evaluations.submit(definition())
        result = wait_until(lambda: finished(evaluations, value["id"]))
        assert all(
            row["native_successes"] == 1 and row["known_outcomes"] == 1 for row in result["results"]
        )
        assert all(
            row["native_success_rate"] is None and row["errors"] == 1 for row in result["results"]
        )
        assert all(cell["status"] == "failed" for cell in result["cells"])
    finally:
        evaluations.close()
        jobs.close()
