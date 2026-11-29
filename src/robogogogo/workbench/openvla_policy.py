"""Local OpenVLA inference with the published LIBERO observation/action conversion.

Checkpoint repositories supply safetensors and metadata. Inference code always
comes from the independently pinned, reviewed OpenVLA base-model revision.
"""

import argparse
import base64
import contextlib
import io
import json
import random
import sys

import numpy as np
from PIL import Image

from .contracts import EnvironmentSpec
from .workflows.models import OPENVLA_CODE_REPO, OPENVLA_CODE_REVISION, RECIPES, validate_pair


def convert_action(value):
    """Published LIBERO conversion: binarize gripper then invert its polarity."""
    action = np.asarray(value, dtype=np.float64).copy()
    if action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError("OpenVLA must return a finite seven-dimensional action")
    action[-1] = -np.sign(2 * action[-1] - 1)
    return action


def policy_image(top_left_rgb, tf):
    # Workbench RGB already has raw OpenGL rows reversed. Reversing columns
    # therefore produces the reference evaluator's raw[::-1, ::-1] orientation.
    pixels = np.asarray(top_left_rgb)[:, ::-1].copy()
    value = tf.io.decode_image(
        tf.image.encode_jpeg(pixels), expand_animations=False, dtype=tf.uint8
    )
    value = tf.image.resize(value, (224, 224), method="lanczos3", antialias=True)
    value = tf.cast(tf.clip_by_value(tf.round(value), 0, 255), tf.uint8)
    value = tf.image.convert_image_dtype(value, tf.float32)[None]
    offset = (1 - np.sqrt(0.9)) / 2
    boxes = [[offset, offset, 1 - offset, 1 - offset]]
    value = tf.image.crop_and_resize(value, boxes, [0], (224, 224))[0]
    value = tf.image.convert_image_dtype(tf.clip_by_value(value, 0, 1), tf.uint8, saturate=True)
    return Image.fromarray(value.numpy()).convert("RGB")


class OpenVLAPolicy:
    def __init__(self, checkpoint, *, device="cuda", revision=None, instruction=None):
        self.checkpoint, self.device = str(checkpoint), device
        self.revision, self.instruction = revision, instruction
        self.loaded, self.ready = False, False

    def reset(self, environment, seed=0):
        spec = EnvironmentSpec.from_dict(environment)
        validate_pair(RECIPES[0], spec.config)
        if (
            len(spec.action_names) != 7
            or not np.array_equal(spec.action_low, [-1.0] * 7)
            or not np.array_equal(spec.action_high, [1.0] * 7)
        ):
            raise ValueError("OpenVLA adapter requires LIBERO's seven bounded native OSC actions")
        controllers = spec.action_semantics.get("controllers", [])
        if (
            len(controllers) != 1
            or controllers[0].get("type") != "OSC_POSE"
            or not controllers[0].get("control_delta", True)
        ):
            raise ValueError("OpenVLA requires the delta OSC_POSE controller")
        self.spec = spec
        if not self.loaded:
            self._load()
        self.torch.manual_seed(seed)
        np.random.seed(seed % 2**32)
        random.seed(seed)
        self.ready = True

    def _load(self):
        import tensorflow as tf
        import torch
        from transformers import (
            AutoConfig,
            AutoImageProcessor,
            AutoModelForVision2Seq,
            AutoProcessor,
            AutoTokenizer,
        )
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        tf.config.set_visible_devices([], "GPU")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("OpenVLA CUDA inference requires an available compatible GPU")

        def code(name):
            return get_class_from_dynamic_module(
                name, OPENVLA_CODE_REPO, revision=OPENVLA_CODE_REVISION
            )

        config_class = code("configuration_prismatic.OpenVLAConfig")
        model_class = code("modeling_prismatic.OpenVLAForActionPrediction")
        image_class = code("processing_prismatic.PrismaticImageProcessor")
        processor_class = code("processing_prismatic.PrismaticProcessor")
        AutoConfig.register("openvla", config_class)
        AutoImageProcessor.register(config_class, image_class)
        AutoProcessor.register(config_class, processor_class)
        AutoModelForVision2Seq.register(config_class, model_class)
        config = config_class.from_pretrained(self.checkpoint)
        if "libero_spatial" not in config.norm_stats:
            raise ValueError("This checkpoint does not have LIBERO Spatial action statistics")
        self.processor = processor_class(
            image_processor=image_class.from_pretrained(self.checkpoint),
            tokenizer=AutoTokenizer.from_pretrained(self.checkpoint, trust_remote_code=False),
        )
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        print(f"Loading trained OpenVLA weights on {self.device}", file=sys.stderr, flush=True)
        self.model, loading = model_class.from_pretrained(
            self.checkpoint,
            config=config,
            torch_dtype=dtype,
            attn_implementation="eager",
            low_cpu_mem_usage=True,
            use_safetensors=True,
            output_loading_info=True,
        )
        if loading.get("missing_keys") or loading.get("mismatched_keys"):
            raise ValueError(
                "Checkpoint parameters are incomplete or incompatible with this OpenVLA adapter"
            )
        self.model.to(self.device).eval()
        self.torch, self.tf, self.dtype = torch, tf, dtype
        self.metadata = dict(
            family="openvla",
            checkpoint=self.checkpoint,
            checkpoint_revision=self.revision,
            code_repository=OPENVLA_CODE_REPO,
            code_revision=OPENVLA_CODE_REVISION,
            unnorm_key="libero_spatial",
            device=self.device,
            torch=str(torch.__version__),
            adapter="openvla-libero-v1",
            uses_proprioception=False,
            image_conversion="top-left agentview horizontal flip; reference JPEG/Lanczos3/0.9 center crop",
            action_conversion="native OSC delta; binary gripper rescale and polarity inversion",
            instruction_override=self.instruction,
        )
        self.loaded = True

    def act(self, request):
        if not self.ready:
            raise RuntimeError("Reset the model with an environment contract first")
        frame = request["images"]["agentview"]
        if frame["encoding"] != "png":
            raise ValueError("OpenVLA expects lossless PNG input from the simulator")
        with Image.open(io.BytesIO(base64.b64decode(frame["data"], validate=True))) as image:
            pixels = np.array(image.convert("RGB"))
        image = policy_image(pixels, self.tf)
        instruction = self.instruction or request["instruction"]
        prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
        inputs = self.processor(prompt, image).to(self.device, dtype=self.dtype)
        with self.torch.inference_mode():
            action = self.model.predict_action(
                **inputs, unnorm_key="libero_spatial", do_sample=False
            )
        return self.spec.validate_action(convert_action(action)).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--instruction")
    args = parser.parse_args()
    model = OpenVLAPolicy(
        args.checkpoint, device=args.device, revision=args.revision, instruction=args.instruction
    )
    for line in sys.stdin:
        request = json.loads(line)
        try:
            with contextlib.redirect_stdout(sys.stderr):
                if request["type"] == "reset":
                    model.reset(request["environment"], seed=request["seed"])
                    response = dict(id=request["id"], ready=True, metadata=model.metadata)
                elif request["type"] == "observation":
                    response = dict(id=request["id"], action=model.act(request))
                else:
                    raise ValueError("Unknown model request")
        except Exception as error:
            response = dict(id=request["id"], error=f"{type(error).__name__}: {error}")
        print(json.dumps(response, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
