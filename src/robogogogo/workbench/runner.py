"""Batch evaluation and collection through the same observation/action boundary."""

import hashlib
import json
import platform
import sys
import time
from dataclasses import replace
from importlib import metadata
from pathlib import Path

import numpy as np

from .backends import make_environment
from .episodes import Episode, EpisodeWriter
from .policies import InstructedPolicy, ProcessPolicy, make_policy


def _progress(message):
    print(f"[run] {message}", file=sys.stderr, flush=True)


def run_suite(
    configs,
    seeds,
    output,
    *,
    policy="random",
    policy_command=None,
    policy_timeout=60,
    record=True,
    max_steps=None,
    live_output=None,
    policy_instruction=None,
    plan=None,
):
    if plan is not None:
        from .plans import validate_plan

        plan = validate_plan(plan)
    if policy_instruction is not None:
        if not isinstance(policy_instruction, str) or len(policy_instruction) > 1000:
            raise ValueError("Policy instruction must be a string of up to 1000 characters")
        policy_instruction = policy_instruction.strip() or None
    if not configs or not seeds or any(type(seed) is not int or seed < 0 for seed in seeds):
        raise ValueError("Provide task configurations and nonnegative integer seeds")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seed list must not contain duplicates")
    if not np.isfinite(policy_timeout) or policy_timeout <= 0:
        raise ValueError("Policy timeout must be positive")
    if policy_command is not None and not policy_command:
        raise ValueError("Policy command cannot be empty")
    if max_steps is not None:
        configs = [replace(c, max_steps=max_steps) for c in configs]
    output = Path(output)
    # A run is immutable evidence; choose a new directory when rerunning it.
    output.mkdir(parents=True, exist_ok=False)
    publisher = None
    if live_output is not None:
        from .live import ScenePublisher

        publisher = ScenePublisher(live_output)
    try:
        tool_version = metadata.version("robogogogo")
    except metadata.PackageNotFoundError:
        tool_version = "source checkout"
    protocol = dict(
        schema="robogogogo-workbench-run-v1",
        tasks=[c.to_dict() for c in configs],
        seeds=list(seeds),
        policy="process" if policy_command else policy,
        policy_command=policy_command,
        policy_timeout=policy_timeout,
        policy_instruction=policy_instruction,
        plan=plan,
        record=record,
        origin="simulation",
        software={
            "robogogogo": tool_version,
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
    )
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2, allow_nan=False) + "\n")
    rows = []
    for task_index, config in enumerate(configs):
        for seed in seeds:
            name = f"task-{task_index:03d}-seed-{seed}"
            started = time.perf_counter()
            env, controller, writer, log = None, None, None, None
            row = dict(
                task_index=task_index,
                backend=config.backend,
                task=config.task,
                robots=list(config.robots),
                seed=seed,
                steps=0,
                success=None,
                total_reward=0.0,
                status="error",
                error=None,
                episode=None,
            )
            inference_times = []
            try:
                _progress(
                    f"Task {task_index + 1}/{len(configs)} · {config.task} · seed {seed}: creating environment"
                )
                env = make_environment(config)
                observation = env.reset(seed)
                from .physics import PhysicsSummary

                physical = PhysicsSummary(config.control_hz)
                physical.observe(getattr(env, "last_physics", None))
                configure_goal = getattr(env, "configure_episode_goal", None)
                if configure_goal is not None:
                    configure_goal(
                        (plan or {}).get("goal")
                        or policy_instruction
                        or env.spec.config.instruction
                    )
                row["native_task"] = {
                    "instruction": env.spec.config.instruction,
                    "backend_version": env.spec.backend_version,
                    "metadata": env.spec.task_metadata,
                }
                observation.validate(env.spec)
                if not np.isclose(observation.timestamp, 0, atol=1e-8, rtol=0):
                    raise ValueError("Reset must return simulation timestamp zero")
                _progress(
                    f"Environment ready: {len(env.spec.action_names)} controls, {len(observation.images)} cameras. Loading policy."
                )
                if publisher:
                    publisher.publish(
                        env.spec, observation, phase="loading_policy", seed=seed, force=True
                    )
                if policy_command:
                    log = (output / f"{name}-policy.log").open("w")
                    controller = ProcessPolicy(
                        policy_command, env.spec, seed=seed, timeout=policy_timeout, stderr=log
                    )
                else:
                    controller = make_policy(policy, env.spec, seed=seed)
                if plan is not None:
                    from .plans import PlannedPolicy

                    controller = PlannedPolicy(controller, env.spec, plan)
                elif policy_instruction:
                    controller = InstructedPolicy(controller, env.spec, policy_instruction)
                if record:
                    writer = EpisodeWriter(
                        output,
                        env.spec,
                        observation,
                        seed=seed,
                        policy=dict(
                            name=protocol["policy"],
                            command=policy_command,
                            runtime=getattr(controller, "metadata", {}),
                        ),
                    )
                row["status"] = "running"
                _progress(
                    f"Policy ready. Running up to {config.max_steps} steps at {config.control_hz} Hz."
                )
                if env.spec.task_metadata.get("terminate_on_native_success") is False:
                    _progress(
                        "Custom instruction: original LIBERO task success is recorded as background feedback; it will not stop this trial. The run continues to its step limit unless cancelled or interrupted."
                    )
                last_progress = time.monotonic()
                if publisher:
                    publisher.publish(
                        env.spec,
                        observation,
                        phase="running",
                        seed=seed,
                        policy=getattr(controller, "metadata", {}),
                        force=True,
                    )
                for step in range(config.max_steps):
                    inference_started = time.perf_counter()
                    action = env.spec.validate_action(
                        controller.act(observation, instruction=env.spec.config.instruction)
                    )
                    inference_times.append(time.perf_counter() - inference_started)
                    result = env.step(action)
                    result.observation.validate(env.spec)
                    if not np.isclose(
                        result.observation.timestamp,
                        (step + 1) / config.control_hz,
                        atol=1e-8,
                        rtol=0,
                    ):
                        raise ValueError(
                            "Backend timestamps do not match the declared control rate"
                        )
                    if not np.isfinite(result.reward):
                        raise ValueError("Backend reward must be finite")
                    if result.success is not None and type(result.success) is not bool:
                        raise ValueError("Backend success must be boolean or unknown")
                    if step + 1 == config.max_steps and not (result.terminated or result.truncated):
                        result = replace(result, truncated=True)
                    if writer:
                        writer.append(action, result)
                    physical.observe(result.diagnostics.get("physics"))
                    if physical.value:
                        row["physics"] = physical.to_dict()
                    row["steps"] = step + 1
                    row["total_reward"] += result.reward
                    row["success"] = result.success
                    observation = result.observation
                    now = time.monotonic()
                    if (
                        step == 0
                        or now - last_progress >= 2
                        or result.terminated
                        or result.truncated
                    ):
                        _progress(
                            f"Step {step + 1}/{config.max_steps} · simulation {observation.timestamp:.2f}s · reward {result.reward:.3f} · native success {result.success}"
                        )
                        last_progress = now
                    if publisher:
                        publisher.publish(
                            env.spec,
                            observation,
                            phase="complete"
                            if (result.terminated or result.truncated)
                            else "running",
                            step=step + 1,
                            seed=seed,
                            action=action,
                            reward=float(result.reward),
                            diagnostics=result.diagnostics,
                            success=result.success,
                            policy=getattr(controller, "metadata", {}),
                            force=result.terminated or result.truncated,
                        )
                    if result.terminated or result.truncated:
                        row["status"] = "terminated" if result.terminated else "truncated"
                        break
                else:
                    row["status"] = "step_limit"
            except Exception as error:
                row["status"], row["error"] = "error", f"{type(error).__name__}: {error}"
                _progress(f"Failed: {row['error']}")
            finally:
                try:
                    if writer is not None and writer.results:
                        archive = output / f"{name}.zip"
                        _progress("Saving and validating the recorded episode.")
                        writer.save(archive, end_reason=row["status"])
                        # Check the produced artifact using the public offline reader.
                        Episode(archive)
                        row["episode"] = archive.name
                        row["episode_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
                except Exception as error:
                    row["status"] = "error"
                    row["error"] = f"Artifact error: {type(error).__name__}: {error}"
                finally:
                    row["policy_runtime"] = getattr(controller, "metadata", {})
                    _progress("Releasing policy and native environment resources.")
                    for resource in (writer, controller, log, env):
                        if resource is not None and hasattr(resource, "close"):
                            try:
                                resource.close()
                            except Exception as error:
                                row["status"] = "error"
                                row["error"] = (
                                    row["error"] or ""
                                ) + f" Cleanup error: {type(error).__name__}: {error}"
            row["mean_inference_seconds"] = (
                float(np.mean(inference_times)) if inference_times else None
            )
            row["p95_inference_seconds"] = (
                float(np.percentile(inference_times, 95)) if inference_times else None
            )
            row["wall_seconds"] = time.perf_counter() - started
            _progress(
                f"Finished {config.task}, seed {seed}: {row['status']} after {row['steps']} steps ({row['wall_seconds']:.1f}s)."
            )
            rows.append(row)
            (output / f"{name}.json").write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    eligible = [r for r in rows if r["error"] is None and r["success"] is not None]
    all_known = len(eligible) == len(rows)
    report = dict(
        **protocol,
        episodes=rows,
        completed=sum(r["error"] is None for r in rows),
        errors=sum(r["error"] is not None for r in rows),
        success_rate=sum(r["success"] for r in eligible) / len(rows) if all_known else None,
        success_denominator=len(rows) if all_known else 0,
        known_outcome_success_rate=sum(r["success"] for r in eligible) / len(eligible)
        if eligible
        else None,
        known_outcome_count=len(eligible),
        scope="Simulation task outcomes only. Unknown success is never inferred from reward. "
        "Random/zero baselines validate plumbing, not learned-policy performance.",
    )
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
