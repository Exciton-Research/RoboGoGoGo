"""Public Runs pages must ship while similarly named experiment data stays private."""

import runpy
from pathlib import Path

import pytest

check_names = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/check_release.py"))[
    "check_names"
]


def test_public_runs_pages_are_allowed_in_their_actual_distribution_locations():
    check_names(
        [
            "studio/app/runs/page.tsx",
            "src/robogogogo/web/runs/index.html",
            "robogogogo/web/runs/__next.runs.__PAGE__.txt",
            "robogogogo/web/_next/static/chunks/app/runs/page-a19c8f.js",
        ]
    )
    check_names(
        ["runs/index.html", "runs/__next._tree.txt", "_next/static/chunks/app/runs/page-a19c8f.js"],
        frontend=True,
    )


@pytest.mark.parametrize(
    "name",
    [
        "runs/index.html",
        "runs/workbench/run.log",
        "runs/model.safetensors",
        "robogogogo/web/runs/model.safetensors",
        "studio/app/runs/weights.pt",
        "robogogogo/web/_next/static/chunks/app/runs/weights.js",
        "src/robogogogo/web/runs/secret.key",
    ],
)
def test_real_experiment_artifacts_stay_excluded(name):
    with pytest.raises(ValueError, match="Local/private|private, cache"):
        check_names([name])
