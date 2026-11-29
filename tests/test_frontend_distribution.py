"""Clean Python/Git installs serve the workbench from the tracked UI archive."""

import subprocess
import sys

from robogogogo import frontend


def test_bundle_extracts_pages_and_repairs_partial_cache(tmp_path):
    directory = frontend.static_directory(tmp_path)
    for page in frontend.REQUIRED_PAGES:
        assert (directory / page).is_file()
    for name in ("openvla", "dual-arm", "xarm"):
        assert (directory / f"examples/{name}.jpg").read_bytes().startswith(b"\xff\xd8")
    assert frontend.static_directory(tmp_path) == directory
    (directory / "examples/index.html").unlink()
    assert frontend.static_directory(tmp_path) == directory
    assert (directory / "examples/index.html").is_file()
    assert not (directory / "examples/panda").exists()


def test_public_module_launches_workbench_without_importing_simulators():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from robogogogo.__main__ import main; "
            "assert not {'jax','torch','mujoco','robosuite','mani_skill'} & sys.modules.keys(); "
            "main(['--help'])",
        ],
        check=True,
        capture_output=True,
    )
