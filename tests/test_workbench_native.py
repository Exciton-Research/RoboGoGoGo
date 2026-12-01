"""Opt-in checks using actual robosuite physics and the actual LeRobot SDK."""

import gc
import json
import os
import sys
from dataclasses import replace

import numpy as np
import pytest
from test_workbench import observation, spec, write_episode

from robogogogo.workbench.backends import make_environment
from robogogogo.workbench.contracts import TaskConfig
from robogogogo.workbench.lerobot_export import export_dataset
from robogogogo.workbench.policies import make_policy
from robogogogo.workbench.workflows.graph import presets


@pytest.mark.skipif(
    not os.environ.get("ROBOGOGOGO_TEST_ROBOSUITE"), reason="Enable native robosuite checks"
)
@pytest.mark.parametrize(
    "task,robots,dimension",
    [
        ("Lift", ("UR5e",), 7),
        ("Stack", ("Sawyer",), 7),
        ("TwoArmLift", ("UR5e", "Sawyer"), 14),
    ],
)
def test_multiple_real_tasks_robot_types_and_two_arm_actions(task, robots, dimension):
    pytest.importorskip("robosuite")
    config = TaskConfig(
        "robosuite",
        task,
        "Execute the configured task.",
        robots=robots,
        max_steps=2,
        cameras=("agentview",),
        camera_size=(48, 64),
        kwargs={"env_configuration": "opposed"} if len(robots) == 2 else {},
    )
    env = make_environment(config)
    try:
        first = env.reset(71)
        repeated = env.reset(71)
        np.testing.assert_array_equal(first.state, repeated.state)
        np.testing.assert_array_equal(first.images["agentview"], repeated.images["agentview"])
        assert len(env.spec.action_names) == dimension
        assert env.spec.action_semantics["controllers"]
        assert first.images["agentview"].shape == (48, 64, 3)
        env.step(np.zeros(dimension))
        assert env.step(np.zeros(dimension)).truncated
    finally:
        env.close()


@pytest.mark.skipif(
    not os.environ.get("ROBOGOGOGO_TEST_ROBOSUITE"), reason="Enable native robosuite checks"
)
def test_native_camera_survives_collection_of_old_reset_contexts():
    pytest.importorskip("robosuite")
    env = make_environment(
        TaskConfig(
            "robosuite",
            "Lift",
            "Lift the cube.",
            robots=("UR5e",),
            max_steps=3,
            cameras=("agentview",),
            camera_size=(128, 128),
        )
    )
    try:
        for seed in [0, 1]:
            initial = env.reset(seed).images["agentview"].astype(float)
            # An abandoned context used to destroy active render buffers here.
            gc.collect()
            for _ in range(3):
                image = env.step(np.zeros(7)).observation.images["agentview"]
                # Zero controls can settle slightly; noise/invalid buffers cannot
                # resemble the unchanged scene across the full camera image.
                assert np.mean(np.abs(image.astype(float) - initial)) < 10
    finally:
        env.close()


@pytest.mark.skipif(
    not os.environ.get("ROBOGOGOGO_TEST_ROBOSUITE"), reason="Enable native robosuite checks"
)
@pytest.mark.parametrize("preset", ["ur5e-lift", "dual-arm"])
def test_motion_check_changes_each_robot_and_camera_against_matched_zero_controls(preset):
    pytest.importorskip("robosuite")
    config = TaskConfig.from_dict(next(row["config"] for row in presets() if row["id"] == preset))
    env = make_environment(replace(config, max_steps=40))
    finals = {}
    try:
        for kind in ["zero", "motion"]:
            initial = frame = env.reset(0)
            controller = make_policy(kind, env.spec, seed=0)
            for _ in range(40):
                frame = env.step(controller.act(frame, instruction=config.instruction)).observation
            finals[kind] = (initial, frame)
        np.testing.assert_allclose(
            finals["zero"][0].state, finals["motion"][0].state, atol=1e-5, rtol=0
        )
        delta = np.abs(finals["motion"][1].state - finals["zero"][1].state)
        for index in range(len(config.robots)):
            fields = [
                i
                for i, name in enumerate(env.spec.state_names)
                if name.startswith(f"robot{index}_")
            ]
            assert delta[fields].max() > 0.001
        for camera in env.spec.camera_shapes:
            a = finals["motion"][1].images[camera].astype(float)
            b = finals["zero"][1].images[camera].astype(float)
            assert np.abs(a - b).mean() > 0.05
    finally:
        env.close()


@pytest.mark.skipif(
    not os.environ.get("ROBOGOGOGO_TEST_LEROBOT"), reason="Enable official SDK checks"
)
def test_official_lerobot_roundtrip_preserves_next_frame_and_task_data(tmp_path):
    pytest.importorskip("lerobot")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    archive = write_episode(tmp_path, replace(spec(), task_metadata={"initial_state_index": 4}))
    second = write_episode(
        tmp_path,
        replace(spec(), task_metadata={"initial_state_index": 9}),
        name="second.zip",
        seed=9,
    )
    output = tmp_path / "dataset"
    report = export_dataset([archive, second], output)
    assert report["episodes"] == 2 and report["frames"] == 6 and not report["uploaded"]
    dataset = LeRobotDataset("local/robogogogo", root=output)
    assert len(dataset) == 6
    row = dataset[2]
    np.testing.assert_allclose(row["observation.state"].numpy(), [2, 2, 2, 2])
    np.testing.assert_allclose(row["next.observation.state"].numpy(), [3, 3, 3, 3])
    np.testing.assert_allclose(row["action"].numpy(), [0.5, 0.5, 0.5])
    np.testing.assert_allclose(row["observation.images.camera_0"].numpy(), 80 / 255)
    np.testing.assert_allclose(row["next.images.camera_0"].numpy(), 120 / 255)
    assert row["next.terminated"].item() and row["next.success"].item()
    metadata = json.loads((output / "robogogogo.json").read_text())
    assert metadata["camera_keys"] == {"head/left": "camera_0"}
    assert metadata["sources"][1]["seed"] == 9
    assert [s["task_metadata"]["initial_state_index"] for s in metadata["sources"]] == [4, 9]
    assert row["task"] == "Move to the target."


def test_export_rejects_different_robot_and_action_contract_before_sdk_import(tmp_path):
    first = write_episode(tmp_path)
    second = write_episode(tmp_path, spec(14), name="other-robot.zip")
    with pytest.raises(ValueError, match="distinct robot"):
        export_dataset([first, second], tmp_path / "invalid-dataset")
    assert not (tmp_path / "invalid-dataset").exists()


@pytest.mark.skipif(
    not os.environ.get("ROBOGOGOGO_TEST_LEROBOT"), reason="Enable real checkpoint checks"
)
def test_actual_lerobot_checkpoint_through_isolated_process(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("lerobot")
    from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    from robogogogo.workbench.lerobot_export import dataset_contract
    from robogogogo.workbench.policies import ProcessPolicy

    torch.set_num_threads(1)
    contract = spec(3)
    config = ACTConfig(
        input_features={
            "observation.state": PolicyFeature(FeatureType.STATE, (4,)),
            "observation.images.camera_0": PolicyFeature(FeatureType.VISUAL, (3, 8, 12)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (3,))},
        normalization_mapping={
            k: NormalizationMode.IDENTITY for k in ("VISUAL", "STATE", "ACTION")
        },
        chunk_size=1,
        n_action_steps=1,
        dim_model=32,
        n_heads=4,
        dim_feedforward=64,
        n_encoder_layers=1,
        n_decoder_layers=1,
        use_vae=False,
        device="cpu",
        pretrained_backbone_weights=None,
    )
    # Random weights exercise integration only; no competence claim or download.
    checkpoint = tmp_path / "checkpoint"
    ACTPolicy(config).save_pretrained(checkpoint)
    before, after = make_pre_post_processors(config)
    before.save_pretrained(checkpoint, config_filename="policy_preprocessor.json")
    after.save_pretrained(checkpoint, config_filename="policy_postprocessor.json")
    metadata = tmp_path / "contract.json"
    metadata.write_text(
        json.dumps(
            dict(dataset_contract=dataset_contract(contract), camera_keys={"head/left": "camera_0"})
        )
    )
    from robogogogo.workbench.checkpoint_files import fingerprint_local_checkpoint

    expected = tmp_path / "expected-checkpoint-files.json"
    expected.write_text(json.dumps(fingerprint_local_checkpoint(checkpoint)))
    process = ProcessPolicy(
        [
            sys.executable,
            "-u",
            "-m",
            "robogogogo.workbench.lerobot_policy",
            "--checkpoint",
            str(checkpoint),
            "--contract",
            str(metadata),
            "--expected-local-files",
            str(expected),
        ],
        contract,
        seed=0,
        timeout=300,
    )
    try:
        assert process.metadata["policy_type"] == "act"
        action = process.act(observation(contract, 0), instruction=contract.config.instruction)
        assert action.shape == (3,) and np.isfinite(action).all()
    finally:
        process.close()
    # Equal vector dimensions cannot bypass a changed control interpretation.
    from dataclasses import replace

    changed = replace(contract, action_semantics={"representation": "joint torque"})
    with pytest.raises(RuntimeError, match="contract does not match"):
        ProcessPolicy(
            [
                sys.executable,
                "-u",
                "-m",
                "robogogogo.workbench.lerobot_policy",
                "--checkpoint",
                str(checkpoint),
                "--contract",
                str(metadata),
            ],
            changed,
            seed=0,
            timeout=300,
        )

    (checkpoint / "model.safetensors").write_bytes(
        b"changed checkpoint after comparison validation"
    )
    with pytest.raises(RuntimeError, match="changed after the source run"):
        ProcessPolicy(
            [
                sys.executable,
                "-u",
                "-m",
                "robogogogo.workbench.lerobot_policy",
                "--checkpoint",
                str(checkpoint),
                "--contract",
                str(metadata),
                "--expected-local-files",
                str(expected),
            ],
            contract,
            seed=0,
            timeout=300,
        )
