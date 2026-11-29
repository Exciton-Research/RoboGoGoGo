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
    signature = hashlib.sha256((root / "pyproject.toml").read_bytes()).hexdigest()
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
                [str(python), "-m", "pip", "install", "-e", str(root)],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
            )
        if result.returncode:
            print(log_path.read_text()[-6000:], file=sys.stderr)
            sys.exit(f"Installation failed. Full log: {log_path}")
        marker.write_text(signature)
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
