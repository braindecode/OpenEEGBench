import math

import pytest
import torch
from braindecode.models import AXON
from torchaudio.functional import resample

from open_eeg_bench.axon import ArenaAXON
from open_eeg_bench.default_configs.backbones import axon
from open_eeg_bench.finetuning import Frozen, FullFinetune, IA3, LoRA
from open_eeg_bench.head import LinearHead


MODEL_KWARGS = dict(
    n_chans=3,
    chs_info=[{"ch_name": name} for name in ("C3", "C4", "Fz")],
    n_outputs=2,
    embed_dim=16,
    depth=1,
    num_heads=2,
    drop_prob=0.0,
)


@pytest.mark.parametrize("sfreq,n_times", [(100, 400), (200, 400), (250, 251)])
def test_matches_braindecode(sfreq, n_times):
    reference = AXON(
        **MODEL_KWARGS, sfreq=200, n_times=math.ceil(n_times * 200 / sfreq)
    ).eval()
    model = ArenaAXON(**MODEL_KWARGS, sfreq=sfreq, n_times=n_times).eval()
    model.load_state_dict(reference.state_dict(), strict=True)
    assert model.sfreq == sfreq
    assert model.n_times == n_times
    assert model.get_output_shape() == (1, 2)
    assert set(model.state_dict()) == set(reference.state_dict())

    x = torch.randn(2, 3, n_times)
    expected_input = resample(x, sfreq, 200)
    with torch.no_grad():
        torch.testing.assert_close(model(x), reference(expected_input), rtol=0, atol=0)
        torch.testing.assert_close(
            model.encode(x), reference.encode(expected_input), rtol=0, atol=0
        )
        for key in ("features", "tokens"):
            torch.testing.assert_close(
                model(x, return_features=True)[key],
                reference(expected_input, return_features=True)[key],
                rtol=0, atol=0,
            )


@pytest.mark.parametrize("strategy", [Frozen(), FullFinetune(), LoRA(r=2), IA3()])
def test_head_replacement_and_training(strategy):
    model = ArenaAXON(**MODEL_KWARGS, sfreq=100, n_times=100)
    config = axon()
    config._check_layers_and_parameters_exist(model)
    LinearHead().apply(model, 2, config.head_module_name)
    x = torch.randn(2, 3, 100)
    model(x)
    model, _ = strategy.apply(model, config)
    output = model(x)
    assert output.shape == (2, 2)
    output.square().mean().backward()
    grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    assert grads and all(torch.isfinite(grad).all() for grad in grads.values())
    if isinstance(strategy, Frozen):
        assert all(name.startswith("final_layer.") for name in grads)
    elif isinstance(strategy, LoRA):
        assert any("lora_" in name for name in grads)
    elif isinstance(strategy, IA3):
        assert any("ia3_" in name for name in grads)
    else:
        assert any(name.startswith("encoder.") for name in grads)


@pytest.mark.parametrize("sfreq", [0, -100, float("nan"), float("inf"), 200.5])
def test_invalid_sampling_rate(sfreq):
    with pytest.raises(ValueError, match="sfreq"):
        ArenaAXON(**MODEL_KWARGS, sfreq=sfreq, n_times=200)


def test_wrong_window_length():
    model = ArenaAXON(**MODEL_KWARGS, sfreq=100, n_times=100)
    with pytest.raises(ValueError, match="Input length"):
        model(torch.zeros(2, 3, 200))
