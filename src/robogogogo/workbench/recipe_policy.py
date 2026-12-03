"""Run reviewed LeRobot LIBERO recipes in an isolated model environment."""

import argparse
import base64
import contextlib
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from .contracts import EnvironmentSpec
from .workflows.models import RECIPES, validate_pair


def decode_observation(request, torch):
    state = np.asarray(request["state"], dtype=np.float32)
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError("LIBERO recipe requires its declared 8D EEF state")
    result = {"observation.state": torch.from_numpy(state), "task": request["instruction"]}
    for camera, key in (("agentview", "image"), ("robot0_eye_in_hand", "image2")):
        value = request["images"][camera]
        if value["encoding"] != "png":
            raise ValueError("Expected lossless PNG observations")
        with Image.open(io.BytesIO(base64.b64decode(value["data"], validate=True))) as image:
            # Canonical dataset images rotate upstream OpenGL RGB by 180 degrees.
            # The environment already converts to top-left origin, so flip X here.
            pixels = np.asarray(image.convert("RGB"))[:, ::-1].copy()
        if pixels.shape != (256, 256, 3):
            raise ValueError("Policy camera must be 256×256 RGB")
        result["observation.images." + key] = (
            torch.from_numpy(pixels).permute(2, 0, 1).float() / 255
        )
    return result


def load_pi05_checkpoint(policy_class, config, checkpoint, device):
    """Load local weights strictly while avoiding a full FP32 CPU model copy."""
    import torch
    from safetensors.torch import load_file

    weights = Path(checkpoint) / "model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(f"Missing PI05 checkpoint weights: {weights}")
    # The upstream constructor starts in FP32 before casting selected parameters.
    # Create that temporary model on the chosen device so GPU inference does not
    # require tens of gigabytes of additional CPU RAM.
    with torch.device(device):
        policy = policy_class(config)
    state = load_file(str(weights), device="cpu")
    converted = policy._convert_openpi_state_dict(state)
    # Upstream's conversion loader catches load errors and returns the initialized
    # model. A runnable policy here must contain the complete saved checkpoint.
    policy.load_state_dict(converted, strict=True)
    return policy


class RecipePolicy:
    def __init__(
        self,
        checkpoint,
        recipe_id,
        *,
        device="cuda",
        experimental_transfer=False,
        revision=None,
        release_sha256=None,
    ):
        from importlib import metadata

        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self.torch, self.device = torch, device
        self.item = {
            **next(value for value in RECIPES if value["id"] == recipe_id),
            "experimental_transfer": experimental_transfer,
        }
        self.checkpoint = Path(checkpoint)
        self.release_binding = None
        if release_sha256:
            from robogogogo_sdk.libero_profiles import MODEL_RUNTIME
            from robogogogo_sdk.model_releases import supported_binding, verify

            manifest = verify(self.checkpoint, release_sha256)
            binding = json.loads((self.checkpoint / "workbench.json").read_text())
            descriptor = json.loads((self.checkpoint / "external-checkpoint.json").read_text())
            if (
                not supported_binding(
                    binding, descriptor, manifest["files"], platform_version="0.21.0"
                )
                or binding.get("adapter") != "lerobot-libero"
            ):
                raise ValueError("This release has no qualified LIBERO policy binding")
            for name, expected in MODEL_RUNTIME.items():
                if metadata.version(name).split("+")[0] != expected:
                    raise ValueError(
                        f"This PI05 release requires {name}=={expected}; prepare the pi05-lerobot runtime"
                    )
            self.release_binding = binding
        print(
            f"[policy] Reading {self.item['family']} checkpoint configuration",
            file=sys.stderr,
            flush=True,
        )
        self.config = PreTrainedConfig.from_pretrained(checkpoint)
        if self.release_binding:
            from robogogogo_sdk.libero_profiles import validate_definition, validate_policy

            validate_policy(json.loads((self.checkpoint / "config.json").read_text()))
            validate_definition(json.loads((self.checkpoint / "environment.json").read_text()))
            self.config.text_tokenizer_name = str(self.checkpoint / "assets/tokenizer")
        if self.config.type != self.item["architecture"]:
            raise ValueError("Checkpoint and selected policy family differ")
        backbone = None
        if self.item.get("backbone_repository"):
            from huggingface_hub import snapshot_download

            backbone = snapshot_download(
                self.item["backbone_repository"],
                revision=self.item["backbone_revision"],
                allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
            )
            self.config.vlm_model_name = backbone
        self.config.device = device
        if hasattr(self.config, "compile_model"):
            self.config.compile_model = (
                False  # Interactive startup; no compiler warm-up before the first action.
            )
        print(
            f"[policy] Loading {self.item['family']} weights for {device}",
            file=sys.stderr,
            flush=True,
        )
        policy_class = get_policy_class(self.config.type)
        if self.config.type == "pi05":
            self.policy = load_pi05_checkpoint(policy_class, self.config, checkpoint, device)
        else:
            self.policy = policy_class.from_pretrained(checkpoint, config=self.config)
        self.policy.to(device).eval()
        print("[policy] Preparing saved observation/action processors", file=sys.stderr, flush=True)
        overrides = {"device_processor": {"device": device}}
        if backbone:
            overrides["tokenizer_processor"] = {"tokenizer_name": backbone}
        if self.config.type == "pi05":
            if self.release_binding:
                overrides["tokenizer_processor"] = {
                    "tokenizer_name": str(self.checkpoint / "assets/tokenizer")
                }
            else:
                from .paligemma import OpenPiTokenizer

                overrides["tokenizer_processor"] = {"tokenizer": OpenPiTokenizer(self.checkpoint)}
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.config,
            pretrained_path=checkpoint,
            preprocessor_overrides=overrides,
        )
        self.metadata = {
            "family": self.item["family"],
            "experimental_transfer": experimental_transfer,
            "training_domain": "LIBERO",
            "recipe": recipe_id,
            "checkpoint": str(checkpoint),
            "revision": revision,
            "checkpoint_source": "pinned Hugging Face snapshot"
            if revision
            else "local files; not a verified Hub revision",
            "uses_instruction": True,
            "action_chunk_steps": self.config.n_action_steps,
            "torch_compile": bool(getattr(self.config, "compile_model", False)),
            "lerobot": metadata.version("lerobot"),
            "torch": str(torch.__version__),
            "device": device,
            "backbone_revision": self.item.get("backbone_revision"),
            "action_bounds_policy": "clip checkpoint outputs to native [-1,1] bounds",
            "adapter": "LIBERO EEF position/axis-angle/gripper, canonical two-camera RGB, saved processors and native OSC actions",
        }
        if self.config.type == "pi05" and not self.release_binding:
            from .paligemma import TOKENIZER_SHA256, TOKENIZER_URL

            self.metadata["tokenizer"] = {"url": TOKENIZER_URL, "sha256": TOKENIZER_SHA256}
        if self.release_binding:
            self.metadata.update(
                release_sha256=release_sha256,
                checkpoint_source="verified portable RoboPolicy release",
                execution_profile=self.release_binding["profile"],
            )
        self.instruction = None
        self.ready = False
        print(
            "[policy] Model loaded; waiting for environment contract validation",
            file=sys.stderr,
            flush=True,
        )

    def reset(self, environment, seed=0):
        spec = EnvironmentSpec.from_dict(environment)
        validate_pair(self.item, spec.config)
        if self.release_binding:
            from robogogogo_sdk.libero_profiles import SUITES

            suite, index = spec.config.task.split("/")
            if spec.config.backend != "libero" or suite not in SUITES or not 0 <= int(index) < 10:
                raise ValueError("This PI05 release requires a declared LIBERO suite/task")
        if len(spec.state_names) != 8 or len(spec.action_names) != 7:
            raise ValueError("Native environment contract differs from the LIBERO recipe")
        if spec.task_metadata.get("state_representation") != "eef_pos_axisangle_gripper":
            raise ValueError(
                "LIBERO recipe requires semantic EEF state, not an arbitrary 8D vector"
            )
        controllers = spec.action_semantics.get("controllers", [])
        osc = [controller for controller in controllers if controller.get("type") == "OSC_POSE"]
        for controller in controllers:
            osc.extend(
                part
                for part in controller.get("body_parts", {}).values()
                if part.get("type") == "OSC_POSE"
            )
        if not osc or any(
            c.get("input_ref_frame", "world") != "world"
            or not np.allclose(c.get("output_max"), [0.05, 0.05, 0.05, 0.5, 0.5, 0.5])
            for c in osc
        ):
            raise ValueError(
                "Native OSC frame/scaling does not match the declared LIBERO action profile"
            )
        self.torch.manual_seed(seed % (2**63))
        self.policy.reset()
        self.instruction = None
        self.ready = True

    def act(self, request):
        if not self.ready:
            raise RuntimeError("Reset the policy with its environment contract before inference")
        changed_instruction = request["instruction"] != self.instruction
        if changed_instruction:
            self.policy.reset()  # Discard cached action chunks at a planned language transition.
            self.instruction = request["instruction"]
        value = decode_observation(request, self.torch)
        with self.torch.inference_mode():
            prepared = self.preprocess(value)
            if changed_instruction:
                # These are the actual model inputs after the saved processors,
                # rather than an echo of the goal stored by the outer runner.
                tokens = prepared["observation.language.tokens"].detach().cpu()
                self.language_input = {
                    "instruction": request["instruction"],
                    "token_sha256": hashlib.sha256(tokens.numpy().tobytes()).hexdigest(),
                    "token_count": int(
                        prepared["observation.language.attention_mask"].sum().item()
                    ),
                }
                print(
                    f"[policy] Tokenized instruction for inference: {request['instruction']!r}",
                    file=sys.stderr,
                    flush=True,
                )
            action = self.postprocess(self.policy.select_action(prepared))
        action = action.detach().float().cpu().numpy().reshape(-1)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("Model returned a non-finite or incorrectly shaped action")
        # Checkpoint processors restore native LIBERO actions. Record clipping explicitly.
        self.last_diagnostics = {
            "language_input": self.language_input,
            "clipped_action_dimensions": int(np.count_nonzero(np.abs(action) > 1)),
            "raw_action_max_abs": float(np.max(np.abs(action))),
        }
        return np.clip(action, -1, 1).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--experimental-transfer", action="store_true")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--revision", help="Resolved checkpoint revision supplied by the model loader"
    )
    parser.add_argument(
        "--release-sha256", help="Verify a portable RoboPolicy release before inference"
    )
    args = parser.parse_args()
    original = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        policy = RecipePolicy(
            args.checkpoint,
            args.recipe,
            device=args.device,
            experimental_transfer=args.experimental_transfer,
            revision=args.revision,
            release_sha256=args.release_sha256,
        )
    for line in sys.stdin:
        request = {}
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                if request["type"] == "reset":
                    policy.reset(request["environment"], request["seed"])
                    response = {"ready": True, "metadata": policy.metadata}
                elif request["type"] == "observation":
                    response = {
                        "action": policy.act(request),
                        "diagnostics": policy.last_diagnostics,
                    }
                else:
                    raise ValueError("Unknown policy request")
            response["id"] = request["id"]
        except Exception as error:
            response = {
                "id": request.get("id") if isinstance(request, dict) else None,
                "error": f"{type(error).__name__}: {error}",
            }
        original.write(json.dumps(response, allow_nan=False) + "\n")
        original.flush()


if __name__ == "__main__":
    main()
