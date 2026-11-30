"""Generate a bounded plan with a manual recipe, OpenAI, or Claude."""

import argparse
import base64
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from ..plans import SCHEMA, STEP_SCHEMA, validate_plan
from .connections import PROVIDERS, Connections


def validate_planner(parameters):
    if not isinstance(parameters, dict) or set(parameters) - {
        "provider",
        "model",
        "steps",
        "budget",
        "images",
        "timeout",
        "sequence",
    }:
        raise ValueError(
            "Planner accepts provider, model, steps, budget, images and timeout; configure keys in Connections"
        )
    provider = parameters.get("provider", "manual")
    if provider not in ("manual", *PROVIDERS):
        raise ValueError("Choose a manual, OpenAI or Anthropic planner")
    budget = parameters.get("budget", 400)
    if type(budget) is not int or not 1 <= budget <= 10000:
        raise ValueError("Planner budget must be between 1 and 10000 simulation steps")
    timeout = parameters.get("timeout", 60)
    if type(timeout) not in (int, float) or not 1 <= timeout <= 120:
        raise ValueError("Planner timeout must be between 1 and 120 seconds")
    if type(parameters.get("images", False)) is not bool:
        raise ValueError("Planner camera sharing must be true or false")
    if not isinstance(parameters.get("model", ""), str) or len(parameters.get("model", "")) > 200:
        raise ValueError("Enter a valid provider model ID")
    sequence = parameters.get("sequence", "")
    if (
        not isinstance(sequence, str)
        or len(sequence) > 8000
        or len([line for line in sequence.splitlines() if line.strip()]) > 8
    ):
        raise ValueError("Use up to eight manual instruction lines")
    if provider == "manual" and parameters.get("steps"):
        validate_plan({"schema": SCHEMA, "goal": "validation", "steps": parameters["steps"]})
    return parameters


def generate(parameters, goal, task, scene, connections, *, transport=None):
    validate_planner(parameters)
    provider, budget = parameters.get("provider", "manual"), parameters.get("budget", 400)
    if provider == "manual":
        lines = [
            line.strip() for line in parameters.get("sequence", "").splitlines() if line.strip()
        ]
        if len(lines) > budget:
            raise ValueError("Each instruction needs at least one simulation step")
        sequence = (
            [
                {
                    "instruction": line,
                    "steps": budget // len(lines) + (1 if i < budget % len(lines) else 0),
                }
                for i, line in enumerate(lines)
            ]
            if lines
            else None
        )
        plan = validate_plan(
            {
                "schema": SCHEMA,
                "goal": goal,
                "steps": parameters.get("steps")
                or sequence
                or [{"instruction": goal, "steps": budget}],
                "provider": "manual",
                "model": None,
                "images_sent": 0,
            }
        )
        if sum(item["steps"] for item in plan["steps"]) > budget:
            raise ValueError("Manual plan exceeds its configured total step budget")
        return plan
    config = connections.get(provider)
    if not config["key"]:
        raise ValueError(
            f"Configure {PROVIDERS[provider]['name']} in Settings → Connections before running this planner"
        )
    model = parameters.get("model") or config["model"]
    if not model:
        raise ValueError("Select a provider model ID in the planner or Connections")
    prompt = json.dumps(
        {
            "goal": goal,
            "environment": task,
            "total_simulation_steps": budget,
            "instruction": "Return 1–8 actionable language instructions for the connected robot policy. Sum of step budgets must not exceed total_simulation_steps. Use only objects described by the task or shown in supplied images. Do not claim success or change the requested goal. Return a plan using submit_plan.",
        }
    )
    image_values = list(scene.get("images", {}).values())[:2] if parameters.get("images") else []
    # Frames come only from the configured simulator, not arbitrary file or URL references.
    for image in image_values:
        if (
            not isinstance(image, str)
            or not image.startswith(("data:image/png;base64,", "data:image/jpeg;base64,"))
            or len(image) > 4_000_000
        ):
            raise ValueError("Planner camera input must be a bounded PNG/JPEG data URL")
        base64.b64decode(image.split(",", 1)[1], validate=True)
    if provider == "openai":
        content = [{"type": "input_text", "text": prompt}] + [
            {"type": "input_image", "image_url": value} for value in image_values
        ]
        payload = {
            "model": model,
            "store": False,
            "input": [{"role": "user", "content": content}],
            "tools": [
                {
                    "type": "function",
                    "name": "submit_plan",
                    "description": "Submit the bounded robot instruction plan.",
                    "parameters": STEP_SCHEMA,
                    "strict": True,
                }
            ],
            "tool_choice": {"type": "function", "name": "submit_plan"},
            "max_output_tokens": 2048,
        }
        headers = {"Authorization": "Bearer " + config["key"]}
    else:
        content = [{"type": "text", "text": prompt}] + [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": value.split(";", 1)[0].removeprefix("data:"),
                    "data": value.split(",", 1)[1],
                },
            }
            for value in image_values
        ]
        payload = {
            "model": model,
            "max_tokens": 2048,
            "messages": [{"role": "user", "content": content}],
            "tools": [
                {
                    "name": "submit_plan",
                    "description": "Submit the bounded robot instruction plan.",
                    "input_schema": STEP_SCHEMA,
                }
            ],
            "tool_choice": {"type": "tool", "name": "submit_plan"},
        }
        headers = {"x-api-key": config["key"], "anthropic-version": "2023-06-01"}
    started = time.monotonic()
    if transport is not None:
        response = transport(
            PROVIDERS[provider]["url"], payload, headers, parameters.get("timeout", 60)
        )
    else:
        request = urllib.request.Request(
            PROVIDERS[provider]["url"],
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", **headers},
        )
        try:
            with urllib.request.urlopen(request, timeout=parameters.get("timeout", 60)) as handle:
                raw = handle.read(1024 * 1024 + 1)
                if len(raw) > 1024 * 1024:
                    raise ValueError("Planner response exceeds 1 MB")
                response = json.loads(raw)
        except urllib.error.HTTPError as error:
            raise RuntimeError(
                f"{PROVIDERS[provider]['name']} request failed with HTTP {error.code}; check credentials, model access and provider status"
            ) from None
        except urllib.error.URLError:
            raise RuntimeError("Planner provider could not be reached") from None
    if provider == "openai":
        calls = [
            v
            for v in response.get("output", [])
            if v.get("type") == "function_call" and v.get("name") == "submit_plan"
        ]
        if len(calls) != 1:
            raise ValueError("Planner did not return exactly one submit_plan call")
        value = json.loads(calls[0]["arguments"])
    else:
        calls = [
            v
            for v in response.get("content", [])
            if v.get("type") == "tool_use" and v.get("name") == "submit_plan"
        ]
        if len(calls) != 1:
            raise ValueError("Planner did not return exactly one submit_plan call")
        value = calls[0]["input"]
    plan = validate_plan(
        {
            "schema": SCHEMA,
            "goal": goal,
            "steps": value.get("steps"),
            "provider": provider,
            "model": response.get("model", model),
            "request_id": response.get("id"),
            "wall_seconds": time.monotonic() - started,
            "usage": response.get("usage", {}),
            "images_sent": len(image_values),
            "input_sha256": hashlib.sha256(
                json.dumps(payload, sort_keys=True).encode()
            ).hexdigest(),
        }
    )
    if sum(item["steps"] for item in plan["steps"]) > budget:
        raise ValueError("Provider plan exceeds the configured simulation-step budget")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--connections", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    value = json.loads(args.request.read_text())
    result = generate(
        value["parameters"],
        value["goal"],
        value.get("task", {}),
        value.get("scene", {}),
        Connections(args.connections),
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        f"Prepared {len(result['steps'])} plan steps with {result['provider']}; transition uses step budgets, not inferred success.",
        flush=True,
    )


if __name__ == "__main__":
    main()
