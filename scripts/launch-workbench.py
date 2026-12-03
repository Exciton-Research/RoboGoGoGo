"""Standard-library bootstrap: install the local app once, then launch its bundled UI."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path


def main():
    if not (3, 12) <= sys.version_info[:2] < (3, 14):
        sys.exit("Use Python 3.12 or 3.13 for the managed simulator environments.")
    root = Path(__file__).resolve().parents[1]
    environment = root / ".venv-launcher"
    python = environment / "bin/python"
    cache = root / "runs/launcher"
    cache.mkdir(parents=True, exist_ok=True)
    (cache / "tmp").mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(TMPDIR=str(cache / "tmp"), PIP_CACHE_DIR=str(cache / "pip-cache"))
    digest = hashlib.sha256((root / "pyproject.toml").read_bytes())
    digest.update(Path(__file__).read_bytes())
    sdk_root = root / "packages/robogogogo-sdk"
    for file in [sdk_root / "pyproject.toml", *sorted((sdk_root / "src").rglob("*"))]:
        if file.is_file() and file.suffix in {".toml", ".py", ".json"}:
            digest.update(file.read_bytes())
    signature = digest.hexdigest()
    marker = environment / ".robogogogo-installed"
    if not python.is_file():
        print("Creating a local RoboGoGoGo environment…", flush=True)
        subprocess.run([sys.executable, "-m", "venv", str(environment)], check=True, env=env)
    if not marker.is_file() or marker.read_text() != signature:
        print(
            "Installing the workbench. First setup may take several minutes; simulators install when you use them.",
            flush=True,
        )
        log_path = cache / "install.log"
        with log_path.open("w") as log:
            result = subprocess.run(
                [str(python), "-m", "pip", "install", "uv>=0.13,<0.14"],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
            )
            if not result.returncode:
                override = cache / "local-sdk-override.txt"
                override.write_text(
                    "robogogogo-sdk @ " + (root / "packages/robogogogo-sdk").as_uri() + "\n"
                )
                result = subprocess.run(
                    [
                        str(environment / "bin/uv"),
                        "pip",
                        "install",
                        "--python",
                        str(python),
                        "--editable",
                        str(root),
                        "--reinstall-package",
                        "robogogogo-sdk",
                        "--overrides",
                        str(override),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
        if result.returncode:
            print(log_path.read_text()[-6000:], file=sys.stderr)
            sys.exit(f"Installation failed. Full log: {log_path}")
        marker.write_text(signature)
    if sys.argv[1:2] == ["integrations"]:
        os.execve(str(python), [str(python), "-m", "robogogogo", *sys.argv[1:]], env)
    if sys.argv[1:2] == ["package"]:
        os.execve(
            str(python),
            [
                str(python),
                "-m",
                "robogogogo",
                "package",
                "--workspace",
                str(root / "runs/visual-workbench"),
                *sys.argv[2:],
            ],
            env,
        )
    os.execve(
        str(python),
        [
            str(python),
            "-m",
            "robogogogo.workbench.workflows",
            "--checkout",
            str(root),
            *sys.argv[1:],
        ],
        env,
    )


if __name__ == "__main__":
    main()
