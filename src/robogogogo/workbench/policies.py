"""Local policy factories and an isolated JSON-lines model-process bridge."""

import base64
import importlib
import io
import json
import queue
import subprocess
import threading
import time

import numpy as np
from PIL import Image


class BaselinePolicy:
    def __init__(self, spec, *, seed, random):
        self.spec, self.random = spec, random
        self.rng = np.random.default_rng(seed)
        self.metadata = {
            "family": "random-baseline" if random else "zero-baseline",
            "uses_instruction": False,
        }

    def act(self, observation, *, instruction):
        if self.random:
            return self.rng.uniform(self.spec.action_low, self.spec.action_high)
        return np.clip(
            np.zeros(len(self.spec.action_names)), self.spec.action_low, self.spec.action_high
        )


class MotionCheckPolicy:
    """Bounded smooth test signals for simulation; never a task-solving policy."""

    metadata = {"family": "motion-check", "uses_instruction": False}

    def __init__(self, spec):
        self.spec = spec
        low, high = np.asarray(spec.action_low), np.asarray(spec.action_high)
        self.center = np.clip(np.zeros(len(low)), low, high)
        self.amplitude = 0.15 * (high - low) / 2
        self.phase = np.arange(len(low)) * 0.35
        reference = spec.action_semantics.get("reference_state")
        self.reference = None
        self.pose_reference = None
        self.anchored = False
        pose = spec.action_semantics.get("reference_pose")
        if spec.action_semantics.get("representation") == "absolute_eef_world_pose":
            if (
                len(low) != 7
                or not isinstance(pose, dict)
                or any(
                    not isinstance(pose.get(key), list)
                    or len(pose[key]) != size
                    or any(name not in spec.state_names for name in pose[key])
                    for key, size in (("position", 3), ("quaternion", 4))
                )
            ):
                raise ValueError(
                    "Absolute EEF motion checks require a declared position/quaternion observation reference"
                )
            self.pose_reference = {
                key: [spec.state_names.index(name) for name in pose[key]]
                for key in ("position", "quaternion")
            }
            self.amplitude = np.array([0.01, 0.01, 0.01, 0.04, 0.04, 0.04, 0.1])
        if reference is not None:
            if (
                not isinstance(reference, list)
                or len(reference) != len(low)
                or any(
                    not isinstance(names, list)
                    or not names
                    or any(name not in spec.state_names for name in names)
                    for names in reference
                )
            ):
                raise ValueError(
                    "Motion check requires its declared reference_state fields in the policy observations"
                )
            self.reference = [
                [spec.state_names.index(name) for name in names] for names in reference
            ]
        elif spec.action_semantics.get("representation") == "joint_position_targets":
            raise ValueError(
                "Motion checks for absolute joint targets need an explicit reference_state mapping"
            )

    def act(self, observation, *, instruction):
        if self.pose_reference is not None and not self.anchored:
            from scipy.spatial.transform import Rotation

            position = observation.state[self.pose_reference["position"]]
            rotation = Rotation.from_quat(
                observation.state[self.pose_reference["quaternion"]]
            ).as_rotvec()
            self.center = np.clip(
                np.r_[position, rotation, 0.0], self.spec.action_low, self.spec.action_high
            )
            self.anchored = True
        if self.reference is not None and not self.anchored:
            self.center = np.clip(
                [sum(observation.state[i] for i in indices) for indices in self.reference],
                self.spec.action_low,
                self.spec.action_high,
            )
            self.anchored = True
        signal = np.sin(2 * np.pi * observation.timestamp / 4 + self.phase + 0.4)
        return self.spec.validate_action(
            np.clip(
                self.center + self.amplitude * signal,
                self.spec.action_low,
                self.spec.action_high,
            )
        )


class InstructedPolicy:
    """Deliver a user goal while retaining the native success-check contract."""

    def __init__(self, policy, spec, instruction):
        self.policy, self.instruction = policy, instruction
        self.metadata = {
            **getattr(policy, "metadata", {}),
            "instruction_override": instruction,
            "effective_instruction": instruction,
            "native_task_instruction": spec.config.instruction,
            "success_scope": "native simulator task; user goal is not independently evaluated",
        }

    def act(self, observation, *, instruction):
        action = self.policy.act(observation, instruction=self.instruction)
        for key in ("language_input", "clipped_action_steps", "clipped_action_dimensions"):
            if key in getattr(self.policy, "metadata", {}):
                self.metadata[key] = self.policy.metadata[key]
        return action

    def close(self):
        if hasattr(self.policy, "close"):
            self.policy.close()


def recorded_instruction(episode):
    policy = episode.manifest.get("policy", {})
    runtime = policy.get("runtime", {}) if isinstance(policy, dict) else {}
    if not isinstance(runtime, dict):
        runtime = {}
    value = runtime.get("effective_instruction") or runtime.get("instruction_override")
    return value if isinstance(value, str) and value.strip() else episode.spec.config.instruction


def transition_instruction(episode, index):
    runtime = episode.manifest.get("policy", {}).get("runtime", {})
    plan = runtime.get("plan")
    if plan:
        from .plans import validate_plan

        plan = validate_plan(plan)
        end = 0
        for item in plan["steps"]:
            end += item["steps"]
            if index < end:
                return item["instruction"]
        return plan["steps"][-1]["instruction"]
    return recorded_instruction(episode)


class ProcessPolicy:
    def __init__(self, command, spec, *, seed, timeout=60, stderr=None):
        if (
            not isinstance(command, list)
            or not command
            or any(not isinstance(x, str) for x in command)
        ):
            raise ValueError("Policy command must be a nonempty argument list")
        if not np.isfinite(timeout) or timeout <= 0:
            raise ValueError("Policy timeout must be positive")
        self.timeout, self.sequence, self.responses = timeout, 0, queue.Queue()
        self.sender = None
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
            text=True,
            bufsize=1,
        )
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        try:
            response = self._exchange(dict(type="reset", environment=spec.to_dict(), seed=seed))
            if response.get("ready") is not True:
                raise ValueError("Policy process did not acknowledge the environment contract")
            self.metadata = response.get("metadata", {})
            if not isinstance(self.metadata, dict):
                raise ValueError("Policy process metadata must be an object")
        except BaseException:
            self.close()
            raise

    def _read(self):
        try:
            for line in self.process.stdout:
                self.responses.put(line)
        finally:
            self.responses.put(None)

    def _exchange(self, request):
        request = {**request, "id": self.sequence}
        self.sequence += 1
        payload = json.dumps(request, allow_nan=False) + "\n"
        sent = queue.Queue()

        def send():
            try:
                self.process.stdin.write(payload)
                self.process.stdin.flush()
                sent.put(None)
            except (OSError, ValueError) as error:
                sent.put(error)

        deadline = time.monotonic() + self.timeout
        self.sender = threading.Thread(target=send, daemon=True)
        self.sender.start()
        try:
            error = sent.get(timeout=self.timeout)
            if error is not None:
                raise BrokenPipeError(str(error))
            line = self.responses.get(timeout=max(0, deadline - time.monotonic()))
        except (BrokenPipeError, queue.Empty) as error:
            self.close()
            raise RuntimeError("Policy process stopped or exceeded its response timeout") from error
        if line is None:
            raise RuntimeError("Policy process exited without a response; inspect policy stderr")
        response = json.loads(line)
        if response.get("id") != request["id"]:
            raise ValueError("Policy response ID does not match its request")
        if "error" in response:
            raise RuntimeError(f"Policy process reported: {response['error']}")
        return response

    def act(self, observation, *, instruction):
        images = {}
        for key, image in observation.images.items():
            buffer = io.BytesIO()
            Image.fromarray(image).save(buffer, format="PNG")
            images[key] = dict(encoding="png", data=base64.b64encode(buffer.getvalue()).decode())
        response = self._exchange(
            dict(
                type="observation",
                instruction=instruction,
                timestamp=observation.timestamp,
                state=observation.state.tolist(),
                images=images,
            )
        )
        diagnostics = response.get("diagnostics", {})
        if isinstance(diagnostics, dict) and "language_input" in diagnostics:
            language = diagnostics["language_input"]
            if (
                not isinstance(language, dict)
                or language.get("instruction") != instruction
                or not isinstance(language.get("token_sha256"), str)
                or len(language["token_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in language["token_sha256"])
                or type(language.get("token_count")) is not int
                or not 1 <= language["token_count"] <= 10000
            ):
                raise ValueError(
                    "Model language input diagnostics do not match the requested instruction"
                )
            self.metadata["language_input"] = dict(language)
        if (
            isinstance(diagnostics, dict)
            and type(diagnostics.get("clipped_action_dimensions")) is int
        ):
            count = diagnostics["clipped_action_dimensions"]
            if not 0 <= count <= len(response["action"]):
                raise ValueError("Invalid model action clipping diagnostics")
            self.metadata["clipped_action_steps"] = self.metadata.get(
                "clipped_action_steps", 0
            ) + int(count > 0)
            self.metadata["clipped_action_dimensions"] = (
                self.metadata.get("clipped_action_dimensions", 0) + count
            )
        return np.asarray(response["action"], dtype=np.float64)

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)
        self.reader.join(timeout=1)
        if self.sender is not None:
            self.sender.join(timeout=1)
        for stream in (self.process.stdin, self.process.stdout):
            if stream is not None:
                stream.close()


def make_policy(identifier, spec, *, seed):
    if identifier == "motion":
        return MotionCheckPolicy(spec)
    if identifier in ("random", "zero"):
        return BaselinePolicy(spec, seed=seed, random=identifier == "random")
    module, separator, factory = identifier.partition(":")
    if not separator or not module or not factory:
        raise ValueError("Policy must be motion, random, zero, or module:factory")
    return getattr(importlib.import_module(module), factory)(spec, seed=seed)
