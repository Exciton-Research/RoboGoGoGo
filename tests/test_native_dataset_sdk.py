import hashlib
import json
import subprocess
import sys

import pytest
from robogogogo_sdk.datasets import canonical_contract, contract_hash, validate_dataset_manifest


def test_contract_hash_is_compatible_with_existing_policy_artifacts():
    spec = dict(
        config=dict(
            backend="gymnasium",
            task="task",
            robots=["Panda"],
            control_hz=20,
            kwargs={"max_steps": 10, "controller": "native"},
        ),
        state_names=["q"],
        action_names=["dq"],
        action_low=[-1],
        action_high=[1],
        action_semantics={"representation": "native"},
        camera_shapes={"rgb": [64, 64, 3]},
    )
    contract = canonical_contract(spec)
    assert contract["kwargs"] == {"controller": "native"}
    assert (
        contract_hash(contract)
        == hashlib.sha256(
            json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    )
    spec["config"]["kwargs"]["max_steps"] = 100
    assert contract_hash(canonical_contract(spec)) == contract_hash(contract)
    spec["config"]["kwargs"]["controller"] = "different"
    assert contract_hash(canonical_contract(spec)) != contract_hash(contract)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import robogogogo_sdk.datasets; assert not {'robogogogo','robopolicy','torch','numpy','jax'} & sys.modules.keys()",
        ],
        check=True,
    )


def test_manifest_rejects_duplicate_archive_use_and_overlap():
    contract = dict(camera_shapes={"rgb": [64, 64, 3]})
    rows = [
        dict(
            path=f"{split}.zip",
            split=split,
            layout_seed=seed,
            sha256="a" * 64,
            steps=1,
            success=True,
            instruction="Lift",
        )
        for split, seed in (("train", 0), ("validation", 1))
    ]
    value = dict(
        schema="robopolicy-dataset-v1",
        complete=True,
        contract=contract,
        contract_sha256=contract_hash(contract),
        camera="rgb",
        episodes=rows,
    )
    validate_dataset_manifest(value)
    rows[1]["path"] = rows[0]["path"]
    with pytest.raises(ValueError, match="distinct"):
        validate_dataset_manifest(value)
