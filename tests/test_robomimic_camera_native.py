"""Opt-in native rendering regression; no weights, training or network required.

Run in the pinned robomimic runtime with a verified environment.json:
ROBOGOGOGO_NATIVE_ROBOMIMIC_DEFINITION=/path/to/environment.json \
PYTHONPATH=src python -m pytest --noconftest -q tests/test_robomimic_camera_native.py
"""

import gc
import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

DEFINITION = os.environ.get("ROBOGOGOGO_NATIVE_ROBOMIMIC_DEFINITION")
pytestmark = pytest.mark.skipif(
    not DEFINITION, reason="Set the native robomimic environment definition"
)


def test_camera_survives_collection_steps_and_repeated_resets():

    from robogogogo.environments.robomimic import RobomimicEnv

    path = Path(DEFINITION)
    env = RobomimicEnv(
        definition=path,
        definition_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        width=128,
        height=128,
        max_steps=32,
    )
    try:
        initial = None
        for _ in range(2):
            observation, _ = env.reset(seed=510000)
            from OpenGL import GL

            if initial is not None:
                np.testing.assert_array_equal(observation["state"], initial)
            initial = observation["state"].copy()
            for _ in range(12):
                before = env.render()
                gc.collect()
                after = env.render()
                assert GL.glGetError() == GL.GL_NO_ERROR, "Native camera framebuffer is invalid"
                # Simulation has not advanced. Rebinding a damaged framebuffer
                # still returns garbage; byte changes alone are not evidence.
                np.testing.assert_array_equal(after, before)
                assert after.dtype == np.uint8 and after.shape == (128, 128, 3)
                observation, _, ended, truncated, _ = env.step(np.zeros(7, dtype=np.float32))
                assert not ended and not truncated
    finally:
        env.close()
