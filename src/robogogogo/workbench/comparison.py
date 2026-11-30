"""Compare recorded run summaries with explicit task/goal/seed matching."""

import hashlib
import html
import json
from pathlib import Path

import numpy as np

from .evaluation import trial_scope


def _conditions(summary):
    tasks = []
    for original in summary.get("tasks", []):
        task = {k: v for k, v in original.items() if k not in ("cameras", "camera_size")}
        task["kwargs"] = {k: v for k, v in task.get("kwargs", {}).items() if k != "state_mode"}
        tasks.append(task)
    return {
        "tasks": tasks,
        "seeds": sorted(summary.get("seeds") or []),
        "instruction": (summary.get("plan") or {}).get("goal") or summary.get("policy_instruction"),
        "budget": [task.get("max_steps") for task in tasks],
    }


def compare_runs(paths, *, labels=None):
    if not 2 <= len(paths) <= 8:
        raise ValueError("Choose 2–8 runs to compare")
    sources, rows, conditions = [], [], []
    for index, path in enumerate(paths):
        path = Path(path)
        source = path / "summary.json" if path.is_dir() else path
        raw = source.read_bytes()
        summary = json.loads(raw)
        if summary.get("source") == "bundled recorded sample" or not summary.get("tasks"):
            raise ValueError("Recorded demos are for replay; compare fresh simulation runs")
        episodes = summary.get("episodes", [])
        if not episodes:
            raise ValueError("Run has no trial outcomes")
        seen = set()
        for episode in episodes:
            identity = (episode.get("task_index", 0), episode["seed"])
            if identity in seen:
                raise ValueError("Run contains duplicate task/seed outcomes")
            seen.add(identity)
        known = [e for e in episodes if e.get("error") is None and e.get("success") is not None]
        errors = sum(e.get("error") is not None for e in episodes)
        successes = sum(e.get("success") is True for e in known)
        conditions.append(_conditions(summary))
        native_rates = successes / len(known) if known else None
        rows.append(
            {
                "label": labels[index] if labels else path.name,
                "evaluation_scopes": [trial_scope(summary, episode) for episode in episodes],
                "trials": len(episodes),
                "known_outcomes": len(known),
                "errors": errors,
                "native_successes": successes,
                "native_success_rate": native_rates if len(known) == len(episodes) else None,
                "known_native_success_rate": native_rates,
                "user_goal_success_rate": None,
                "mean_steps": float(np.mean([e["steps"] for e in episodes])),
                "mean_inference_seconds": float(
                    np.mean(
                        [
                            e["mean_inference_seconds"]
                            for e in episodes
                            if e.get("mean_inference_seconds") is not None
                        ]
                    )
                )
                if any(e.get("mean_inference_seconds") is not None for e in episodes)
                else None,
                "wall_seconds": sum(e.get("wall_seconds", 0) for e in episodes),
                "policy": summary.get("policy"),
                "policy_command": summary.get("policy_command"),
                "plan": summary.get("plan"),
                "observations": [
                    {k: t.get(k) for k in ("cameras", "camera_size", "kwargs")}
                    for t in summary["tasks"]
                ],
                "episodes": episodes,
            }
        )
        sources.append({"sha256": hashlib.sha256(raw).hexdigest(), "name": source.parent.name})
    matched = all(c == conditions[0] for c in conditions[1:])
    actual_keys = [{(e.get("task_index", 0), e["seed"]) for e in row["episodes"]} for row in rows]
    matched = matched and all(k == actual_keys[0] for k in actual_keys[1:])
    return {
        "schema": "robogogogo-comparison-v1",
        "matched_conditions": matched,
        "conditions": conditions,
        "sources": sources,
        "runs": rows,
        "notes": [
            "Native success measures the configured simulator task; arbitrary language-goal success is not independently evaluated.",
            "Model camera inputs and preprocessing are shown separately; comparisons describe the complete configured policy stack.",
            "Mean policy request measures each control-step policy request, including cached chunk actions; loading time is included only in wall time.",
            "Errors and unknown outcomes remain in the denominator; aggregate success is withheld unless every outcome is known.",
        ]
        + (
            []
            if matched
            else [
                "Task, goal, seed coverage or step budgets differ. This is a descriptive comparison, not a matched experiment."
            ]
        ),
    }


def write_comparison(paths, directory, *, labels=None):
    result = compare_runs(paths, labels=labels)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    cells = []
    for row in result["runs"]:
        rate = (
            "unknown" if row["native_success_rate"] is None else f"{row['native_success_rate']:.1%}"
        )
        latency = (
            "not recorded"
            if row["mean_inference_seconds"] is None
            else f"{row['mean_inference_seconds'] * 1000:.1f} ms"
        )
        cells.append(
            f"<tr><td>{html.escape(str(row['label']))}<br><small>{html.escape('; '.join(dict.fromkeys(scope['label'] for scope in row['evaluation_scopes'])))}</small></td><td>{row['trials']}</td><td>{rate}</td><td>{row['errors']}</td><td>{latency}</td><td>{row['mean_steps']:.1f}</td></tr>"
        )
    document = '<!doctype html><meta charset="utf-8"><title>robogogogo · Run comparison</title><style>body{font:16px system-ui;background:#14171d;color:#edf2fa;margin:40px}table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:14px;border-bottom:1px solid #394252}p,li{color:#a8b3c6}a{color:#a7c6ff}</style>'
    document += (
        "<h1>Run comparison</h1><p>"
        + (
            "Matched task, goal, seeds and step budgets."
            if result["matched_conditions"]
            else "Conditions differ; interpret descriptively."
        )
        + "</p><table><tr><th>Policy stack</th><th>Trials</th><th>Native success</th><th>Errors</th><th>Mean policy request</th><th>Mean steps</th></tr>"
        + "".join(cells)
        + "</table><ul>"
        + "".join("<li>" + html.escape(note) + "</li>" for note in result["notes"])
        + '</ul><a href="comparison.json">Download complete comparison and provenance</a>'
    )
    (directory / "index.html").write_text(document)
    return result
