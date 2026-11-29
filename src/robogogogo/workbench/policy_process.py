"""Expose a Python policy factory through the isolated JSON-lines model protocol.

Example: python -m robogogogo.workbench.policy_process --factory my_vla:build
Run this in the model's own environment; the simulator remains in its runtime.
"""

import argparse
import base64
import contextlib
import io
import json
import sys

import numpy as np
from PIL import Image

from .contracts import EnvironmentSpec, Observation
from .policies import make_policy


def serve(factory, source, output):
    policy, spec = None, None
    try:
        for line in source:
            request = {}
            try:
                if len(line) > 16 * 1024 * 1024:
                    raise ValueError("Policy request exceeds 16 MB")
                request = json.loads(line)
                with contextlib.redirect_stdout(sys.stderr):
                    if request.get("type") == "reset":
                        if policy is not None and hasattr(policy, "close"):
                            policy.close()
                        spec = EnvironmentSpec.from_dict(request["environment"])
                        policy = make_policy(factory, spec, seed=request["seed"])
                        response = {
                            "ready": True,
                            "metadata": {"factory": factory, **getattr(policy, "metadata", {})},
                        }
                    elif request.get("type") == "observation":
                        if policy is None or spec is None:
                            raise ValueError("Reset the model with an environment contract first")
                        images = {}
                        for camera, value in request["images"].items():
                            if value.get("encoding") != "png" or camera not in spec.camera_shapes:
                                raise ValueError("Unknown camera or unsupported image encoding")
                            with Image.open(
                                io.BytesIO(base64.b64decode(value["data"], validate=True))
                            ) as image:
                                if (image.height, image.width, 3) != spec.camera_shapes[camera]:
                                    raise ValueError(
                                        "Model image does not match the camera contract"
                                    )
                                images[camera] = np.asarray(image.convert("RGB"))
                        observation = Observation(
                            np.asarray(request["state"], dtype=np.float32),
                            images,
                            request["timestamp"],
                        )
                        observation.validate(spec)
                        action = spec.validate_action(
                            policy.act(observation, instruction=request["instruction"])
                        )
                        response = {"action": action.tolist()}
                    else:
                        raise ValueError("Unknown policy request")
                response["id"] = request.get("id")
            except Exception as error:
                response = {
                    "id": request.get("id") if isinstance(request, dict) else None,
                    "error": f"{type(error).__name__}: {error}",
                }
            output.write(json.dumps(response, allow_nan=False) + "\n")
            output.flush()
    finally:
        if policy is not None and hasattr(policy, "close"):
            with contextlib.redirect_stdout(sys.stderr):
                policy.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--factory", required=True, help="Importable module:factory in this model environment"
    )
    args = parser.parse_args()
    serve(args.factory, sys.stdin, sys.stdout)


if __name__ == "__main__":
    main()
