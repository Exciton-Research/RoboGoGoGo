"""Install a simulator into a private virtualenv, using the app's package source."""

import json
import os
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

EXTRAS = {
    "ufactory": "ufactory",
    "robosuite": "workbench",
    "gymnasium": "workbench",
    "lerobot": "lerobot",
    "openvla": "openvla",
    "lerobot-cuda": "lerobot",
    "vla-lerobot": "vla-lerobot",
    "vla-lerobot-cpu": "vla-lerobot",
    "libero": "libero",
    "maniskill": "maniskill",
    "robocasa": "robocasa",
}


def package_requirement(backend):
    distribution = metadata.distribution("robogogogo")
    extra = EXTRAS[backend]
    cached = os.environ.get("ROBOGOGOGO_PACKAGE_SOURCE")
    if cached:
        return f"robogogogo[{extra}] @ {cached}"
    direct = distribution.read_text("direct_url.json")
    if direct:
        source = json.loads(direct)
        url = source["url"]
        if "vcs_info" in source:
            url = f"{source['vcs_info']['vcs']}+{url}@{source['vcs_info']['commit_id']}"
        return f"robogogogo[{extra}] @ {url}"
    return f"robogogogo[{extra}]=={distribution.version}"


def install(backend, directory):
    directory = Path(directory).resolve()
    if backend not in EXTRAS:
        raise ValueError("Unknown environment")
    executable = Path(sys.executable).parent / "uv"
    uv = str(executable) if executable.is_file() else shutil.which("uv")
    if not uv:
        raise RuntimeError(
            "Reinstall the workbench package to obtain its managed environment installer (uv)"
        )
    cache = directory.parent.parent
    os.environ.setdefault("UV_HTTP_TIMEOUT", "300")
    os.environ["UV_CACHE_DIR"] = str(cache / "uv-cache")
    os.environ["UV_PYTHON_INSTALL_DIR"] = str(cache / "python")
    if not (directory / "bin/python").is_file():
        subprocess.run(
            [
                uv,
                "venv",
                "--python",
                "3.11" if backend == "ufactory" else "3.12",
                "--seed",
                str(directory),
            ],
            check=True,
        )
    python = str(directory / "bin/python")

    def pip_install(*requirements):
        subprocess.run([uv, "pip", "install", "--python", python, *requirements], check=True)

    if backend in ("maniskill", "libero", "robocasa", "ufactory"):
        cuda = backend == "maniskill" and sys.platform.startswith("linux")
        index = "https://download.pytorch.org/whl/" + ("cu126" if cuda else "cpu")
        command = ["torch==2.7.1"]
        if backend == "robocasa":
            command += ["torchvision==0.22.1"]
        pip_install(*command, "--index-url", index)
    if backend in ("openvla", "vla-lerobot", "vla-lerobot-cpu") and sys.platform == "darwin":
        pip_install("torch==2.7.1", "torchvision==0.22.1")
    elif backend in ("lerobot-cuda", "openvla", "vla-lerobot"):
        pip_install(
            "torch==2.7.1",
            "torchvision==0.22.1",
            "--index-url",
            "https://download.pytorch.org/whl/cu126",
        )
    if backend == "vla-lerobot-cpu" and sys.platform.startswith("linux"):
        pip_install(
            "torch==2.7.1",
            "torchvision==0.22.1",
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
        )
    if backend == "lerobot" and sys.platform.startswith("linux"):
        pip_install(
            "torch>=2.7,<2.16",
            "torchvision>=0.22,<0.30",
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
        )
    pip_install(package_requirement(backend))


if __name__ == "__main__":
    install(*sys.argv[1:])
