"""Default backbone configurations for all supported architectures."""

from open_eeg_bench.backbone import PretrainedBackbone
from open_eeg_bench.normalization import (
    DivideByConstant,
    MinMaxScale,
    PercentileScale,
    WindowZScore,
)


def biot(**overrides) -> PretrainedBackbone:
    defaults = dict(
        model_cls="braindecode.models.BIOT",
        # w1, w2 are the two Linear layers inside FeedForward blocks
        peft_ff_modules=["w1", "w2"],
        normalization=PercentileScale(q=95.0),
        hub_repo="braindecode/biot-pretrained-prest-16chs",
        hub_revision="f85518e962fa33a3d0c5e2255b38dfedf108a788",
        training_required_modules=["encoder.channel_tokens"],
    )
    defaults.update(overrides)
    return PretrainedBackbone(**defaults)


def labram(**overrides) -> PretrainedBackbone:
    defaults = dict(
        model_cls="braindecode.models.InterpolatedLaBraM",
        # mlp.0 and mlp.2 are the two Linear layers inside the MLP block
        peft_ff_modules=["mlp.0", "mlp.2"],
        # temporal_embedding is an nn.Parameter trained for n_times=3000 only
        # (shape mismatch with other n_times → must be retrained from scratch)
        training_required_parameters=["temporal_embedding"],
        normalization=DivideByConstant(factor=100.0),
        hub_repo="braindecode/labram-pretrained",
        hub_revision="0563b6c626e7b40d9a36653b763715db94d945d7",
    )
    defaults.update(overrides)
    return PretrainedBackbone(**defaults)


def bendr(**overrides) -> PretrainedBackbone:
    defaults = dict(
        model_cls="braindecode.models.InterpolatedBENDR",
        # linear1, linear2 are the FFN layers in TransformerEncoderLayer
        peft_ff_modules=["linear1", "linear2"],
        normalization=MinMaxScale(),
        hub_repo="braindecode/braindecode-bendr",
        hub_revision="191f221cd56de8203899ea9a8d0f43238724f8b6",
    )
    defaults.update(overrides)
    return PretrainedBackbone(**defaults)


def cbramod(**overrides) -> PretrainedBackbone:
    defaults = dict(
        model_cls="braindecode.models.CBraMod",
        # linear1, linear2 are the FFN layers in CrissCrossTransformerEncoderLayer
        peft_ff_modules=["linear1", "linear2"],
        normalization=DivideByConstant(factor=100.0),
        hub_repo="braindecode/cbramod-pretrained",
        hub_revision="584cdc415913739a05d84bf0c1cb3db397764507",
    )
    defaults.update(overrides)
    return PretrainedBackbone(**defaults)


def signal_jepa(**overrides) -> PretrainedBackbone:
    defaults = dict(
        model_cls="braindecode.models.InterpolatedSignalJEPA",
        # linear1, linear2 are the FFN layers in TransformerEncoderLayer
        peft_ff_modules=["linear1", "linear2"],
        hub_repo="braindecode/signal-jepa",
        hub_revision="9e20126cf5c6c52824f065015897f4134f8e83a0",
    )
    defaults.update(overrides)
    return PretrainedBackbone(**defaults)


def reve(**overrides) -> PretrainedBackbone:
    defaults = dict(
        model_cls="braindecode.models.REVE",
        # net.1, net.3 are the two Linear layers inside FeedForward.net
        peft_ff_modules=["net.1", "net.3"],
        normalization=WindowZScore(clip_sigma=15.0),
        hub_repo="brain-bzh/reve-base",
        hub_revision="88f6d2113e5cd8fd2f98763af33656a3c7b6347a",
    )
    defaults.update(overrides)
    return PretrainedBackbone(**defaults)


def eegpt(**overrides) -> PretrainedBackbone:
    defaults = dict(
        # model_cls="braindecode.models.EEGPT",
        # model_cls="braindecode.models.InterpolatedEEGPT",
        model_cls="open_eeg_bench.backbone_utils.InterpolatedEEGPT",
        model_kwargs={"chan_proj_type": "none", "n_chans_target": 19},
        peft_ff_modules=["qkv", "fc1", "fc2"],
        normalization=WindowZScore(),
        hub_repo="braindecode/eegpt-pretrained",
        hub_revision="e41cb3ae2ce4fd9eb736862292c91f8128d15618",
    )
    defaults.update(overrides)
    return PretrainedBackbone(**defaults)


ALL_BACKBONES = {
    "biot": biot,
    "labram": labram,
    "bendr": bendr,
    "cbramod": cbramod,
    "signal_jepa": signal_jepa,
    "reve": reve,
    "eegpt": eegpt,
}
