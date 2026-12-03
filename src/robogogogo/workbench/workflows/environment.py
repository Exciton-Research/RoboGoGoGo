"""Install a simulator into a private virtualenv, using the app's package source."""

import json
import os
import shutil
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

from ..runtime_status import (
    PROBE_MODULES,
    RUNTIME_PROFILES,
    probe_imports,
    read_receipt,
    write_receipt,
)

EXTRAS = {
    "online-model-based": "model-based",
    "online-rl": "online-rl",
    "pi05-lerobot": "pi05-lerobot",
    "playground": "playground",
    "genesis": "genesis",
    "dm-control": "dm-control",
    "metaworld": "metaworld",
    "gym-robotics": "gym-robotics",
    "robomimic": "robomimic",
    "diffusion-toolhang": "diffusion-toolhang",
    "ufactory": "ufactory",
    "sb3-panda": "sb3-panda",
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

# First imports can load large CUDA libraries from a cold filesystem cache.
# Keep ordinary health probes short; setup is already a long-running worker job.
SETUP_IMPORT_TIMEOUT = 300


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


def _install_diffusion_namespace(uv, python, cache):
    """The pinned upstream setup.py omits namespace packages from regular wheels."""
    from ..diffusion_toolhang import CODE_REVISION

    source = cache / "vendor" / f"diffusion-policy-{CODE_REVISION}"
    head = (
        subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True
        )
        if source.is_dir()
        else None
    )
    if head is None or head.returncode:
        source.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", str(source)], check=True)
        remote = subprocess.run(
            ["git", "-C", str(source), "remote", "get-url", "origin"],
            capture_output=True,
            text=True,
        )
        if remote.returncode:
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(source),
                    "remote",
                    "add",
                    "origin",
                    "https://github.com/real-stanford/diffusion_policy.git",
                ],
                check=True,
            )
        elif remote.stdout.strip() != "https://github.com/real-stanford/diffusion_policy.git":
            raise ValueError("Cached Diffusion Policy source remote changed")
        for command in (
            ["git", "-C", str(source), "fetch", "--depth", "1", "origin", CODE_REVISION],
            ["git", "-C", str(source), "checkout", "--detach", "FETCH_HEAD"],
        ):
            subprocess.run(command, check=True)
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != CODE_REVISION:
        raise ValueError("Cached Diffusion Policy source revision changed")
    original = subprocess.check_output(
        ["git", "-C", str(source), "show", "HEAD:setup.py"], text=True
    )
    patched = original.replace("find_packages", "find_namespace_packages").replace(
        "find_namespace_packages()", "find_namespace_packages(include=['diffusion_policy*'])"
    )
    setup = source / "setup.py"
    if setup.read_text() not in (original, patched):
        raise ValueError("Cached Diffusion Policy setup.py changed")
    changed = subprocess.check_output(
        ["git", "-C", str(source), "diff", "--name-only", "HEAD"], text=True
    ).splitlines()
    if any(name != "setup.py" for name in changed):
        raise ValueError("Cached Diffusion Policy inference code changed")
    setup.write_text(patched)
    wheels = cache / "vendor-wheels" / CODE_REVISION
    wheels.mkdir(parents=True, exist_ok=True)
    print(
        "[setup] Building the pinned Diffusion Policy source with namespace-package discovery",
        flush=True,
    )
    subprocess.run([uv, "build", "--wheel", "--out-dir", str(wheels), str(source)], check=True)
    wheel = next(wheels.glob("*.whl"))
    subprocess.run(
        [uv, "pip", "install", "--python", python, "--no-deps", "--reinstall", str(wheel)],
        check=True,
    )


def _install(backend, directory):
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
                "3.11" if backend in ("ufactory", "sb3-panda") else "3.12",
                "--seed",
                str(directory),
            ],
            check=True,
        )
    python = str(directory / "bin/python")

    def pip_install(*requirements):
        subprocess.run(
            [uv, "pip", "install", "--python", python, *requirements],
            check=True,
            env={
                **os.environ,
                "PATH": str(directory / "bin") + os.pathsep + os.environ.get("PATH", ""),
            },
        )

    write_receipt(
        directory,
        dict(
            status="installing",
            runtime=backend,
            started_at=time.time(),
            app_version=metadata.version("robogogogo"),
        ),
    )
    if backend == "robomimic":
        pip_install("cmake>=3.22,<4")
    if backend in (
        "online-rl",
        "online-model-based",
        "maniskill",
        "libero",
        "robocasa",
        "ufactory",
        "sb3-panda",
        "genesis",
        "playground",
        "diffusion-toolhang",
        "robomimic",
    ):
        cuda = backend == "maniskill" and sys.platform.startswith("linux")
        index = "https://download.pytorch.org/whl/" + ("cu126" if cuda else "cpu")
        profile_torch = RUNTIME_PROFILES.get(backend, {}).get("requirements", {}).get("torch")
        command = [
            f"torch=={profile_torch}"
            if profile_torch
            else {
                "genesis": "torch==2.8.0",
                "playground": "torch==2.8.0",
            }.get(backend, "torch==2.7.1")
        ]
        if backend in ("robocasa", "robomimic"):
            command += ["torchvision==0.22.1"]
        pip_install(*command, "--index-url", index)
    if backend == "pi05-lerobot":
        if not sys.platform.startswith("linux"):
            raise ValueError("The qualified PI05 CUDA runtime currently requires Linux")
        pip_install(
            "torch==2.14.1",
            "torchvision==0.29.1",
            "--index-url",
            "https://download.pytorch.org/whl/cu132",
        )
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
    requirement = package_requirement(backend)
    # A source checkout already contains the SDK. Resolve it locally instead of
    # downloading this same repository again for every private runtime.
    source = os.environ.get("ROBOGOGOGO_PACKAGE_SOURCE", "")
    overrides = []
    if source.startswith("file://"):
        from urllib.parse import unquote, urlparse

        sdk = Path(unquote(urlparse(source).path)) / "packages/robogogogo-sdk"
        if (sdk / "pyproject.toml").is_file():
            override = cache / "local-sdk-override.txt"
            override.write_text("robogogogo-sdk @ " + sdk.as_uri() + "\n")
            overrides = ["--overrides", str(override)]
    if backend in {"online-rl", "online-model-based"} and source.startswith("file://"):
        # A source edit may retain the same distribution version and URI.
        pip_install(requirement, *overrides, "--reinstall-package", "robogogogo")
    else:
        pip_install(requirement, *overrides)
    if backend == "diffusion-toolhang":
        _install_diffusion_namespace(uv, python, cache)
    print("[setup] Checking installed dependency compatibility", flush=True)
    subprocess.run([uv, "pip", "check", "--python", python], check=True)
    print(
        f"[setup] Checking runtime imports before marking setup ready (up to {SETUP_IMPORT_TIMEOUT}s)",
        flush=True,
    )
    imports = probe_imports(
        python, PROBE_MODULES[backend], timeout=SETUP_IMPORT_TIMEOUT, details=True
    )
    if not imports["ok"]:
        if imports.get("error_detail"):
            print(f"[setup] {imports['error_detail']}", file=sys.stderr, flush=True)
        raise RuntimeError(
            f"Runtime import check failed: {imports.get('module') or 'process'} ({imports['error_type']}). Setup remains incomplete; inspect the run log and retry."
        )
    inventory_code = "import json,platform; from importlib.metadata import distributions; print(json.dumps({'python_version':platform.python_version(),'packages':{d.metadata['Name'].lower().replace('_','-'):d.version for d in distributions() if d.metadata['Name']}}))"
    result = subprocess.run(
        [python, "-I", "-c", inventory_code], capture_output=True, text=True, check=True
    )
    inventory = json.loads(result.stdout)
    write_receipt(
        directory,
        dict(
            status="ready",
            runtime=backend,
            completed_at=time.time(),
            app_version=metadata.version("robogogogo"),
            dependency_check="passed",
            imports=imports,
            **inventory,
        ),
    )
    print("[setup] Runtime ready; exact installed package versions saved locally", flush=True)


def install(backend, directory):
    import fcntl

    directory = Path(directory).resolve()
    if backend not in EXTRAS:
        raise ValueError("Unknown environment")
    profile = RUNTIME_PROFILES.get(backend)
    previous = read_receipt(directory / "bin/python") if profile else None
    superseded = (
        previous
        and previous.get("status") == "ready"
        and any(
            str(previous["packages"].get(name, "")).split("+", 1)[0] != expected
            for name, expected in profile["requirements"].items()
        )
    )
    if profile and (directory.name in (backend, f".venv-{backend}") or superseded):
        raise RuntimeError(
            "This runtime has a qualified replacement. Restart RoboGoGoGo to prepare "
            "its new runtime directory; the previous environment was left intact. "
            "For explicit setup, choose a new directory."
        )
    directory.parent.mkdir(parents=True, exist_ok=True)
    with (directory.parent / f".{directory.name}.setup.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(
                "Setup is already running for this runtime. Wait for it to finish before retrying."
            ) from None
        try:
            _install(backend, directory)
        except Exception as error:
            receipt = read_receipt(directory / "bin/python")
            if receipt and receipt.get("status") == "installing":
                try:
                    write_receipt(
                        directory,
                        dict(
                            status="failed",
                            runtime=backend,
                            failed_at=time.time(),
                            app_version=metadata.version("robogogogo"),
                            error_type=type(error).__name__,
                        ),
                    )
                except OSError:
                    pass
            raise


if __name__ == "__main__":
    install(*sys.argv[1:])
