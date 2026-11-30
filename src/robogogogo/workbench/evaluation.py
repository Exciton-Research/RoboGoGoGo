"""Separate execution, native task feedback, and instruction-following evidence."""


def evaluation_scope(*, policy=None, runtime=None, instruction=None, native_instruction=None):
    runtime = runtime if isinstance(runtime, dict) else {}
    instruction = (
        instruction
        or runtime.get("effective_instruction")
        or runtime.get("instruction_override")
        or native_instruction
    )
    numeric_goal = runtime.get("uses_numeric_goal") is True
    state_policy = runtime.get("state_policy") is True
    baseline = not (numeric_goal or state_policy) and (
        policy in ("motion", "random", "zero") or runtime.get("uses_instruction") is False
    )
    same = bool(
        instruction
        and native_instruction
        and " ".join(instruction.casefold().split())
        == " ".join(native_instruction.casefold().split())
    )
    if numeric_goal:
        label = "Native numeric target; this policy does not interpret language instructions"
    elif state_policy:
        label = "State/image policy; native task feedback does not establish language following"
    elif baseline:
        label = "Baseline check; does not follow language goals"
    elif same:
        label = "Native task criterion matches the configured instruction"
    else:
        label = "Custom or unknown instruction; goal completion is not independently evaluated"
    return {
        "purpose": "numeric_goal"
        if numeric_goal
        else "state_policy"
        if state_policy
        else "baseline"
        if baseline
        else "policy",
        "instruction_matches_native_task": same,
        "label": label,
        "policy_instruction": instruction,
        "native_instruction": native_instruction,
    }


def trial_scope(summary, episode):
    tasks = summary.get("tasks", [])
    index = episode.get("task_index", 0)
    task = tasks[index] if 0 <= index < len(tasks) else {}
    return evaluation_scope(
        policy=summary.get("policy"),
        runtime=episode.get("policy_runtime"),
        instruction=(summary.get("plan") or {}).get("goal") or summary.get("policy_instruction"),
        native_instruction=(episode.get("native_task") or {}).get("instruction")
        or task.get("instruction"),
    )
