"""Local PI05 loading must use the complete checkpoint, never random fallback weights."""

from types import SimpleNamespace

import pytest


def policy_class():
    torch = pytest.importorskip("torch")

    class Policy(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.layer = torch.nn.Linear(2, 1)

        def _convert_openpi_state_dict(self, values):
            return {key.removeprefix("saved."): value for key, value in values.items()}

    return torch, Policy


def test_pi05_loader_restores_saved_values_and_requires_all_keys(tmp_path):
    safetensors = pytest.importorskip("safetensors.torch")
    torch, Policy = policy_class()
    from robogogogo.workbench.recipe_policy import load_pi05_checkpoint

    checkpoint = tmp_path / "model.safetensors"
    safetensors.save_file(
        {"saved.layer.weight": torch.tensor([[2.0, 3.0]]), "saved.layer.bias": torch.tensor([4.0])},
        str(checkpoint),
    )
    loaded = load_pi05_checkpoint(Policy, SimpleNamespace(), tmp_path, "cpu")
    torch.testing.assert_close(loaded.layer(torch.tensor([[1.0, 1.0]])), torch.tensor([[9.0]]))
    safetensors.save_file({"saved.layer.weight": torch.tensor([[2.0, 3.0]])}, str(checkpoint))
    with pytest.raises(RuntimeError, match="Missing key"):
        load_pi05_checkpoint(Policy, SimpleNamespace(), tmp_path, "cpu")


def test_pi05_loader_rejects_missing_weights_before_constructing_model(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors.torch")
    from robogogogo.workbench.recipe_policy import load_pi05_checkpoint

    def unexpected(config):
        pytest.fail("Missing checkpoint must not allocate a model")

    with pytest.raises(FileNotFoundError, match="Missing PI05 checkpoint"):
        load_pi05_checkpoint(unexpected, SimpleNamespace(), tmp_path, "cpu")
