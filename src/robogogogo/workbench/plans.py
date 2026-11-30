"""Bounded language plans executed by a compatible low-level policy."""

import copy

SCHEMA = "robogogogo-plan-v1"
STEP_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"instruction": {"type": "string"}, "steps": {"type": "integer"}},
                "required": ["instruction", "steps"],
            },
        }
    },
    "required": ["steps"],
}


def validate_plan(plan):
    if not isinstance(plan, dict) or plan.get("schema") != SCHEMA:
        raise ValueError(f"Expected {SCHEMA}")
    goal = plan.get("goal")
    if not isinstance(goal, str) or not goal.strip() or len(goal) > 1000:
        raise ValueError("Plan requires the original goal")
    steps = plan.get("steps")
    if not isinstance(steps, list) or not 1 <= len(steps) <= 8:
        raise ValueError("A plan requires 1–8 instruction steps")
    for item in steps:
        if not isinstance(item, dict) or set(item) != {"instruction", "steps"}:
            raise ValueError("Each plan step has an instruction and simulation-step budget")
        if (
            not isinstance(item["instruction"], str)
            or not item["instruction"].strip()
            or len(item["instruction"]) > 1000
        ):
            raise ValueError("Plan instructions must contain 1–1000 characters")
        if type(item["steps"]) is not int or not 1 <= item["steps"] <= 10000:
            raise ValueError("Plan step budgets must be between 1 and 10000")
    if sum(item["steps"] for item in steps) > 10000:
        raise ValueError("Plan exceeds 10000 simulation steps")
    return copy.deepcopy(plan)


class PlannedPolicy:
    """Switch instructions on explicit step budgets; never infer subtask success."""

    def __init__(self, policy, spec, plan):
        self.policy = policy
        self.plan = validate_plan(plan)
        self.step = 0
        self.active_instruction = self.plan["steps"][0]["instruction"]
        self.metadata = {
            **getattr(policy, "metadata", {}),
            "plan": self.plan,
            "effective_instruction": self.plan["goal"],
            "native_task_instruction": spec.config.instruction,
            "success_scope": "native simulator task; plan/goal success not independently evaluated",
            "plan_transition": "fixed simulation-step budget; no subtask-success claim",
        }

    def act(self, observation, *, instruction):
        end = 0
        for index, item in enumerate(self.plan["steps"]):
            end += item["steps"]
            if self.step < end or index == len(self.plan["steps"]) - 1:
                self.active_instruction = item["instruction"]
                self.metadata.update(
                    plan_step=index + 1, active_instruction=self.active_instruction
                )
                break
        self.step += 1
        action = self.policy.act(observation, instruction=self.active_instruction)
        for key in ("language_input", "clipped_action_steps", "clipped_action_dimensions"):
            if key in getattr(self.policy, "metadata", {}):
                self.metadata[key] = self.policy.metadata[key]
        return action

    def close(self):
        if hasattr(self.policy, "close"):
            self.policy.close()
