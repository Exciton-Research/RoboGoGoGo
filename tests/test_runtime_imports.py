"""Metadata workers stay lightweight while public contract exports stay compatible."""

import subprocess
import sys
from pathlib import Path


def isolated(program):
    source = str(Path(__file__).resolve().parents[1] / "src")
    result = subprocess.run(
        [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {source!r});\n" + program],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_metadata_worker_does_not_load_numerical_or_simulator_frameworks():
    isolated("""import robogogogo.workbench.workflows.runtime_check
assert not ({'numpy','torch','jax','mujoco'} & sys.modules.keys())
""")


def test_lazy_workbench_contract_exports_preserve_public_identity():
    isolated("""import robogogogo.workbench as workbench
assert 'numpy' not in sys.modules
assert set(workbench.__all__) <= set(dir(workbench))
from robogogogo.workbench import TaskConfig, EnvironmentSpec, Observation, StepResult
from robogogogo.workbench import contracts
for name in workbench.__all__:
 assert getattr(workbench,name) is getattr(contracts,name)
try:
 workbench.not_a_contract
except AttributeError:
 pass
else:
 raise AssertionError('Unknown public attribute must raise AttributeError')
""")
