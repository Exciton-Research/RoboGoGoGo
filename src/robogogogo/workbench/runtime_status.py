"""Runtime locations, setup receipts and bounded probes; no simulator imports."""

import json
import os
import subprocess
import sys
import uuid
from importlib import metadata
from pathlib import Path

RUNTIMES = {
    "online-model-based": ("runs/workbench/.venv-online-model-based", "tensordict"),
    "online-rl": ("runs/workbench/.venv-online-rl", "stable-baselines3"),
    "pi05-lerobot": ("runs/workbench/.venv-pi05-lerobot", "lerobot"),
    "playground": ("runs/workbench/.venv-playground", "playground"),
    "raisim": ("runs/workbench/.venv-raisim", "raisimpy"),
    "genesis": ("runs/workbench/.venv-genesis", "genesis-world"),
    "dm-control": ("runs/workbench/.venv-dm-control", "dm-control"),
    "metaworld": ("runs/workbench/.venv-metaworld", "metaworld"),
    "gym-robotics": ("runs/workbench/.venv-gym-robotics", "gymnasium-robotics"),
    "robomimic": ("runs/workbench/.venv-robomimic", "robomimic"),
    "diffusion-toolhang": ("runs/workbench/.venv-diffusion-toolhang", "diffusion-policy"),
    "ufactory": ("runs/workbench/.venv-ufactory", "panda-gym"),
    "sb3-panda": ("runs/workbench/.venv-sb3-panda", "sb3-contrib"),
    "robosuite": (".venv-workbench", "robosuite"),
    "gymnasium": (".venv-workbench", "gymnasium"),
    "libero": ("runs/workbench/.venv-libero", "hf-libero"),
    "maniskill": ("runs/workbench/.venv-maniskill", "mani-skill"),
    "robocasa": ("runs/workbench/.venv-robocasa", "robocasa"),
    "lerobot": (".venv-lerobot", "lerobot"),
    "openvla": ("runs/workbench/.venv-openvla", "transformers"),
    "lerobot-cuda": ("runs/workbench/.venv-lerobot-cuda", "lerobot"),
    "vla-lerobot": ("runs/workbench/.venv-vla-lerobot", "lerobot"),
    "vla-lerobot-cpu": ("runs/workbench/.venv-vla-lerobot-cpu", "lerobot"),
}
# Qualified replacements use new directories; previous runtimes remain available.
RUNTIME_PROFILES = {
    "online-rl": {
        "revision": "sac292-torch213-physics1",
        "requirements": {
            "torch": "2.13.0",
            "stable-baselines3": "2.9.2",
            "gymnasium": "1.4.0",
            "robosuite": "1.5.2",
            "mujoco": "3.3.7",
            "gymnasium-robotics": "1.4.2",
            "numpy": "1.26.4",
        },
    },
    "pi05-lerobot": {
        "revision": "torch214-cu132",
        "requirements": {
            "torch": "2.14.1",
            "torchvision": "0.29.1",
            "transformers": "5.22.2",
            "lerobot": "0.7.0",
        },
    },
    "sb3-panda": {"revision": "torch213", "requirements": {"torch": "2.13.0"}},
}
RUNTIME_PROFILES["online-model-based"] = {
    "revision": "tdmpc2-332f19e-cpu1",
    "requirements": {**RUNTIME_PROFILES["online-rl"]["requirements"], "tensordict": "0.8.3"},
}
RECEIPT = "robogogogo-runtime.json"
PROBE_MODULES = {
    "online-model-based": ["torch", "tensordict", "robosuite", "robogogogo._vendor.tdmpc2.tdmpc2"],
    "online-rl": ["torch", "stable_baselines3", "robosuite", "gymnasium_robotics", "safetensors"],
    "pi05-lerobot": ["torch", "torchvision", "transformers", "lerobot.policies.pi05.modeling_pi05"],
    "playground": ["mujoco_playground", "torch"],
    "raisim": ["raisimpy"],
    "genesis": ["genesis", "torch"],
    "dm-control": ["dm_control.suite", "mujoco"],
    "metaworld": ["metaworld", "mujoco"],
    "gym-robotics": ["gymnasium_robotics", "mujoco"],
    "robomimic": [
        "mujoco",
        "robosuite",
        "robomimic",
        "robomimic.utils.file_utils",
        "gymnasium",
        "torch",
        "torchvision",
        "safetensors",
    ],
    "diffusion-toolhang": [
        "numpy",
        "mujoco",
        "robosuite",
        "torch",
        "diffusers",
        "diffusion_policy.policy.diffusion_transformer_lowdim_policy",
    ],
    "ufactory": ["gymnasium", "pybullet", "panda_gym", "torch"],
    "sb3-panda": [
        "gymnasium",
        "pybullet",
        "panda_gym",
        "torch",
        "sb3_contrib.tqc.policies",
        "safetensors",
    ],
    "robosuite": ["mujoco", "robosuite"],
    "gymnasium": ["gymnasium", "mujoco"],
    "libero": ["numpy", "mujoco", "torch"],
    "maniskill": ["torch", "sapien"],
    "robocasa": ["mujoco", "robosuite"],
    "lerobot": ["torch", "torchvision", "lerobot"],
    "lerobot-cuda": ["torch", "torchvision", "lerobot"],
    "openvla": ["torch", "torchvision", "transformers", "timm"],
    "vla-lerobot": ["torch", "torchvision", "transformers", "lerobot"],
    "vla-lerobot-cpu": ["torch", "torchvision", "transformers", "lerobot"],
}


def runtime_directory(workspace, identity):
    if identity not in RUNTIMES:
        raise ValueError("Choose a registered runtime")
    revision = RUNTIME_PROFILES.get(identity, {}).get("revision")
    name = f"{identity}-{revision}" if revision else identity
    return Path(workspace) / "environments" / name


def runtime_python(workspace, checkout, identity):
    if identity not in RUNTIMES:
        raise ValueError("Choose a registered runtime")
    if identity == "raisim" and os.environ.get("ROBOGOGOGO_RAISIM_PYTHON"):
        return str(Path(os.environ["ROBOGOGOGO_RAISIM_PYTHON"]).expanduser().resolve()), "external"
    managed = runtime_directory(workspace, identity) / "bin/python"
    if managed.is_file():
        return str(managed), "workspace"
    if checkout:
        directory = Path(checkout) / RUNTIMES[identity][0]
        revision = RUNTIME_PROFILES.get(identity, {}).get("revision")
        if revision:
            directory = directory.with_name(f"{directory.name}-{revision}")
        candidate = directory / "bin/python"
        if candidate.is_file():
            return str(candidate), "checkout"
    return sys.executable, "application"


def read_receipt(python):
    path = Path(python).parent.parent / RECEIPT
    if not path.exists():
        return None
    try:
        if path.stat().st_size > 2_000_000:
            raise ValueError("Oversized runtime receipt")
        value = json.loads(path.read_text())
        if not isinstance(value, dict) or value.get("schema") != "robogogogo-runtime-v1":
            raise ValueError("Invalid runtime receipt")
        if value.get("status") == "ready" and (
            value.get("dependency_check") != "passed"
            or not isinstance(value.get("packages"), dict)
            or not isinstance(value.get("imports"), dict)
            or value["imports"].get("ok") is not True
            or not isinstance(value.get("app_version"), str)
        ):
            raise ValueError("Incomplete ready receipt")
        return value
    except (OSError, ValueError):
        return {"status": "invalid"}


def write_receipt(directory, value):
    path = Path(directory) / RECEIPT
    if value.get("status") == "installing" and path.is_file():
        previous = read_receipt(Path(directory) / "bin/python")
        if previous and previous.get("status") == "ready":
            history = Path(directory) / "robogogogo-runtime-history"
            history.mkdir(exist_ok=True)
            (history / f"{uuid.uuid4().hex}.json").write_text(json.dumps(previous, indent=2) + "\n")
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps({"schema": "robogogogo-runtime-v1", **value}, indent=2) + "\n")
    temporary.replace(path)


def probe_imports(python, modules, *, timeout=30, details=False):
    # JSON is the final output line; dependencies may print during import.
    code = """import importlib,json
result={'ok':True,'checked':[]}
for name in MODULES:
 print(json.dumps({'checked':result['checked'],'module':name}),flush=True)
 try:
  importlib.import_module(name)
  result['checked'].append(name)
 except Exception as error:
  result.update(ok=False,module=name,error_type=type(error).__name__,error_detail=str(error)[:4000])
  break
print(json.dumps(result))
""".replace("MODULES", repr(list(modules)))
    try:
        result = subprocess.run(
            [str(python), "-I", "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout,
            env={
                **os.environ,
                "PYTHONDONTWRITEBYTECODE": "1",
                **(
                    {
                        "PYGLET_HEADLESS": "true",
                        "PYOPENGL_PLATFORM": os.environ.get("PYOPENGL_PLATFORM", "egl"),
                    }
                    if "genesis" in modules and sys.platform.startswith("linux")
                    else {}
                ),
            },
        )
        value = json.loads(result.stdout.strip().splitlines()[-1])
        if result.returncode or not isinstance(value, dict) or type(value.get("ok")) is not bool:
            raise ValueError("Invalid import probe response")
        if not details:
            value.pop("error_detail", None)
        return value
    except subprocess.TimeoutExpired as error:
        # Keep the last announced import, even if it never returned. TimeoutExpired
        # may carry bytes despite text=True. Dependency banners are not probe events.
        output = error.stdout or ""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        progress = {}
        for line in output.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if (
                isinstance(event, dict)
                and isinstance(event.get("checked"), list)
                and all(isinstance(name, str) for name in event["checked"])
                and isinstance(event.get("module"), str)
            ):
                progress = event
        value = dict(
            ok=False,
            checked=progress.get("checked", []),
            error_type="Timeout",
            module=progress.get("module"),
        )
        if details:
            value["error_detail"] = (
                f"Import check exceeded {timeout} seconds while importing "
                f"{value['module'] or 'runtime dependencies'}."
            )
        return value
    except (OSError, ValueError, IndexError):
        return dict(ok=False, checked=[], error_type="ProbeFailed", module=None)


def inspect_runtime(python, identity, *, deep=False, metadata_timeout=8):
    if identity == "raisim":
        from .raisim_backend import SETUP_MESSAGE, activation_key

        imports = probe_imports(python, ["raisimpy"], timeout=metadata_timeout)
        ready = imports["ok"] and activation_key().is_file()
        return dict(
            id=identity,
            installed=ready,
            state="available" if ready else "sdk_required",
            setup_verified=False,
            message="User-installed RaiSim2 SDK; task/camera execution still needs native validation."
            if ready
            else SETUP_MESSAGE,
            imports=imports,
        )
    receipt = read_receipt(python)
    if receipt is not None and receipt.get("status") != "ready":
        return dict(
            id=identity,
            installed=False,
            state="incomplete",
            setup_status=receipt.get("status"),
            message="Setup is active or did not finish. After any active setup stops, rerun the workflow to repair this runtime.",
        )
    package = RUNTIMES[identity][1]
    # Inspect the distributions Python actually resolves. Scanning every METADATA
    # file is slow on busy disks and can pick an inactive duplicate distribution
    # from a reused dependency environment instead of the active version.
    required = RUNTIME_PROFILES.get(identity, {}).get("requirements", {})
    tracked = sorted(set(receipt["packages"] if receipt else ()) | set(required))
    code = """import json
from importlib.metadata import version, PackageNotFoundError

def installed(name):
 try:
  return version(name)
 except PackageNotFoundError:
  return None

print(json.dumps([version(PACKAGE), version('robogogogo'),
                  {name:installed(name) for name in TRACKED}]))
""".replace("PACKAGE", repr(package)).replace("TRACKED", repr(tracked))
    try:
        result = subprocess.run(
            [str(python), "-I", "-c", code],
            capture_output=True,
            text=True,
            timeout=metadata_timeout,
        )
        if result.returncode:
            raise ValueError("Runtime package unavailable")
        package_version, app_version, packages = json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        return dict(
            id=identity,
            installed=False,
            state="probe_timeout",
            message=(
                f"Runtime inspection for {identity} exceeded {metadata_timeout:g} seconds. "
                "The existing environment was left intact. Check the run log for details."
            ),
        )
    except (OSError, ValueError, TypeError):
        return dict(
            id=identity,
            installed=False,
            state="not_installed",
            message="Prepared automatically when a workflow needs this runtime.",
        )
    if any(
        (packages.get(name) or "").split("+", 1)[0] != expected
        for name, expected in required.items()
    ):
        return dict(
            id=identity,
            installed=False,
            state="update_needed",
            package_version=package_version,
            message="This runtime does not match its qualified dependency profile. Rerun the workflow to prepare the replacement runtime; previous runtime directories are retained.",
        )
    if app_version != metadata.version("robogogogo") or (
        receipt and receipt.get("app_version") != app_version
    ):
        return dict(
            id=identity,
            installed=False,
            state="update_needed",
            package_version=package_version,
            message="This runtime belongs to another app version. Rerun its workflow to update it locally.",
        )
    if receipt and any(
        packages.get(name) != version for name, version in receipt["packages"].items()
    ):
        return dict(
            id=identity,
            installed=False,
            state="changed",
            message="Installed dependencies changed since managed setup. Rerun the workflow to check and repair this runtime.",
        )
    value = dict(
        id=identity,
        installed=True,
        state="ready" if receipt else "available",
        package_version=package_version,
        app_version=app_version,
        setup_verified=bool(receipt),
        message="Managed setup completed and dependency checks passed."
        if receipt
        else "Version metadata is available; no completed managed-setup receipt exists.",
    )
    if receipt:
        value["setup"] = {
            key: receipt[key]
            for key in ("completed_at", "python_version", "packages")
            if key in receipt
        }
    # The publisher's ordinary wheel can contain metadata without its namespace
    # modules. A manual installation must prove those imports before use.
    if deep or (identity == "diffusion-toolhang" and receipt is None):
        value["imports"] = probe_imports(python, PROBE_MODULES[identity])
        if not value["imports"]["ok"]:
            value.update(
                installed=False,
                state="broken",
                message="A required runtime import failed. Rerun setup and inspect the workflow logs before model inference.",
            )
    return value


def runtime_inventory(workspace, checkout=None):
    result = []
    for identity in RUNTIMES:
        python, source = runtime_python(workspace, checkout, identity)
        value = inspect_runtime(python, identity)
        value.update(source=source, python=python if value["installed"] else None)
        result.append(value)
    return result
