"""Local environment adapter conformance checks using real native observations."""

import hashlib
import json
import platform
import sys
from importlib import metadata
from pathlib import Path

import numpy as np

from .backends import make_environment, providers
from .contracts import EnvironmentSpec
from .episodes import Episode, EpisodeWriter
from .policies import make_policy


def _identity(spec):
    return hashlib.sha256(
        json.dumps(spec.to_dict(), sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def check_environment(config, output, *, seed=0, steps=4):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an integer between 0 and 2^32-1")
    if type(steps) is not int or not 1 <= steps <= config.max_steps:
        raise ValueError("Check steps must be between 1 and the configured episode limit")
    provider = providers().get(config.backend)
    if provider is None:
        raise ValueError(f"Install an environment adapter for {config.backend}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": "robogogogo-adapter-check-v1",
        "status": "failed",
        "scope": "Environment I/O and recording conformance; no task competence, "
        "policy transfer or benchmark score is established.",
        "configuration": config.to_dict(),
        "seed": seed,
        "requested_steps": steps,
        "provider": provider,
        "application_version": metadata.version("robogogogo"),
        "python_version": platform.python_version(),
        "checks": [],
    }
    env, writer = None, None
    try:
        env = make_environment(config)
        initial = env.reset(seed)
        initial.validate(env.spec)
        spec = env.spec
        if spec.config.backend != config.backend:
            raise ValueError("Adapter changed its declared backend identity")
        if not isinstance(spec.action_semantics, dict) or not spec.action_semantics:
            raise ValueError("Adapter must declare action semantics")
        identity = _identity(spec)
        if _identity(EnvironmentSpec.from_dict(spec.to_dict())) != identity:
            raise ValueError("Environment contract does not round-trip")
        report["checks"].append("contract_round_trip")
        first_state = initial.state.copy()
        initial = env.reset(seed)
        initial.validate(env.spec)
        if _identity(env.spec) != identity:
            raise ValueError("Environment contract changed between resets")
        report["repeated_seed_state_equal"] = bool(
            np.allclose(first_state, initial.state, atol=1e-6, rtol=0)
        )
        report["checks"].append("repeat_reset")
        writer = EpisodeWriter(output, spec, initial, seed=seed, policy="adapter-check:zero")
        policy = make_policy("zero", spec, seed=seed)
        for _ in range(steps):
            action = spec.validate_action(policy.act(initial, instruction=spec.config.instruction))
            result = env.step(action)
            if type(result.terminated) is not bool or type(result.truncated) is not bool:
                raise ValueError("Termination and truncation must be boolean")
            if _identity(env.spec) != identity:
                raise ValueError("Environment contract changed during an episode")
            writer.append(action, result)
            initial = result.observation
            if result.terminated or result.truncated:
                break
        report["checks"].append("step_and_time_alignment")
        archive = output / "episode.zip"
        writer.save(archive, end_reason="adapter-conformance")
        episode = Episode(archive)
        for index in range(episode.steps + 1):
            episode.images(index)
        if episode.steps != len(writer.results):
            raise ValueError("Recording length changed during export")
        np.testing.assert_array_equal(
            episode.data["state"], np.stack([f[0] for f in writer.frames])
        )
        report.update(
            steps=episode.steps,
            contract_sha256=identity,
            environment=spec.to_dict(),
            episode={
                "path": archive.name,
                "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
            },
            success_known=bool(episode.data["success_known"].any()),
        )
        report["checks"].append("episode_round_trip")
        report["status"] = "passed"
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    finally:
        for resource in (writer, env):
            if resource is not None:
                try:
                    resource.close()
                except Exception as error:
                    report.update(status="failed", error=f"Cleanup {type(error).__name__}: {error}")
        (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def main(argv=None):
    import argparse

    from .contracts import TaskConfig
    from .integrations import integration_catalog

    parser = argparse.ArgumentParser(description="Discover integrations and check native adapters")
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="Inspect adapters and reviewed policy pairings")
    listing.add_argument("--json", action="store_true")
    check = commands.add_parser("check-environment", help="Run a local native conformance check")
    check.add_argument("--config", type=Path, required=True)
    check.add_argument("--output", type=Path, required=True)
    check.add_argument("--seed", type=int, default=0)
    check.add_argument("--steps", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            result = integration_catalog()
            if args.json:
                print(json.dumps(result, indent=2, allow_nan=False))
            else:
                for item in result["integrations"]:
                    print(f"{item['id']:<44} {item['level']:<12} {item['runtime']}")
                print("\n" + result["scope"])
            return 0
        result = check_environment(
            TaskConfig.from_dict(json.loads(args.config.read_text())),
            args.output,
            seed=args.seed,
            steps=args.steps,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result["status"] == "passed" else 1
    except (OSError, ValueError, TypeError, ImportError) as error:
        print(f"Integration check: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
