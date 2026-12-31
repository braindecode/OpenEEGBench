"""Test that all default configs instantiate and pass pydantic validation."""

import pandas as pd
import pytest

from open_eeg_bench.default_configs.backbones import ALL_BACKBONES
from open_eeg_bench.default_configs import ALL_FINETUNING, ALL_HEADS
from open_eeg_bench.default_configs.datasets import ALL_DATASETS
from open_eeg_bench.experiment import Experiment
from open_eeg_bench.dataset import PredefinedSplitter
from open_eeg_bench.finetuning import Frozen, FullFinetune
from open_eeg_bench.head import OriginalHead


@pytest.mark.parametrize("factory", ALL_BACKBONES.values(), ids=lambda f: f.__name__)
def test_backbone_instantiation(factory):
    cfg = factory()
    assert cfg.peft_target_modules  # non-empty


@pytest.mark.parametrize("cls", ALL_HEADS.values(), ids=lambda c: c.__name__)
def test_head_instantiation(cls):
    cfg = cls()
    assert cfg.kind


@pytest.mark.parametrize("cls", ALL_FINETUNING.values(), ids=lambda c: c.__name__)
def test_finetuning_instantiation(cls):
    cfg = cls()
    assert cfg.kind


@pytest.mark.parametrize("factory", ALL_DATASETS.values(), ids=lambda f: f.__name__)
def test_dataset_instantiation(factory):
    cfg = factory()
    assert cfg.hf_id


def test_experiment_instantiation():
    """Minimal experiment config validates successfully."""
    from open_eeg_bench.default_configs.backbones import biot
    from open_eeg_bench.default_configs.datasets import arithmetic_zyma2019

    exp = Experiment(
        backbone=biot(),
        dataset=arithmetic_zyma2019(),
    )
    assert exp.seed == 0


def test_frozen_with_original_head_rejected():
    """Frozen encoder + original head should fail validation."""
    from open_eeg_bench.default_configs.backbones import biot
    from open_eeg_bench.default_configs.datasets import arithmetic_zyma2019

    with pytest.raises(ValueError, match="Frozen.*OriginalHead"):
        Experiment(
            backbone=biot(),
            head=OriginalHead(),
            finetuning=Frozen(),
            dataset=arithmetic_zyma2019(),
        )


def test_predefined_splitter_both_val_sources_rejected():
    """Providing both val_values and val_size should fail."""
    with pytest.raises(ValueError, match="Exactly one of val_values or val_size"):
        PredefinedSplitter(
            metadata_key="train",
            train_values=[True],
            val_values=[False],
            val_size=5,
            test_values=[False],
        )


def test_predefined_splitter_no_val_source_rejected():
    """Providing neither val_values nor val_size should fail."""
    with pytest.raises(ValueError, match="Exactly one of val_values or val_size"):
        PredefinedSplitter(
            metadata_key="train",
            train_values=[True],
            test_values=[False],
        )


def test_predefined_splitter_val_size_returns_dataset_indices():
    """The split must not depend on where the training rows are in the dataset."""
    metadata = pd.DataFrame(
        [("eval", f"e{i // 10}") for i in range(30)]
        + [("train", f"t{i // 10}") for i in range(100)],
        columns=["split", "subject"],
    )
    splitter = PredefinedSplitter(
        metadata_key="split",
        train_values=["train"],
        val_size=0.2,
        test_values=["eval"],
    )
    train, val, test = splitter.split(list(range(len(metadata))), metadata)

    assert sorted([*train.indices, *val.indices]) == list(range(30, 130))
    assert list(test.indices) == list(range(30))
    subjects = metadata["subject"]
    assert not set(subjects[train.indices]) & set(subjects[val.indices])


def test_full_finetune_with_original_head_accepted():
    """Full finetune + original head should be valid."""
    from open_eeg_bench.default_configs.backbones import biot
    from open_eeg_bench.default_configs.datasets import arithmetic_zyma2019

    exp = Experiment(
        backbone=biot(),
        head=OriginalHead(),
        finetuning=FullFinetune(),
        dataset=arithmetic_zyma2019(),
    )
    assert exp.finetuning.kind == "full"


def test_training_has_sgd_kind():
    from open_eeg_bench.training import Training
    t = Training()
    assert t.kind == "sgd"


def test_ridge_probing_training_instantiation():
    from open_eeg_bench.training import RidgeProbingTraining
    t = RidgeProbingTraining()
    assert t.kind == "ridge"
    assert t.batch_size == 64
    assert t.lambdas is None


def test_ridge_requires_flatten_head():
    """Ridge training without FlattenHead must be rejected."""
    from open_eeg_bench.default_configs.backbones import biot
    from open_eeg_bench.default_configs.datasets import arithmetic_zyma2019
    from open_eeg_bench.training import RidgeProbingTraining
    from open_eeg_bench.head import LinearHead

    with pytest.raises(ValueError, match="FlattenHead"):
        Experiment(
            backbone=biot(),
            head=LinearHead(),
            finetuning=Frozen(),
            dataset=arithmetic_zyma2019(),
            training=RidgeProbingTraining(),
        )


def test_flatten_head_requires_ridge():
    """FlattenHead outside ridge training must be rejected."""
    from open_eeg_bench.default_configs.backbones import biot
    from open_eeg_bench.default_configs.datasets import arithmetic_zyma2019
    from open_eeg_bench.head import FlattenHead
    from open_eeg_bench.training import Training

    with pytest.raises(ValueError, match="FlattenHead"):
        Experiment(
            backbone=biot(),
            head=FlattenHead(),
            finetuning=Frozen(),
            dataset=arithmetic_zyma2019(),
            training=Training(),
        )


def test_ridge_requires_frozen():
    """Ridge training with non-Frozen finetuning must be rejected."""
    from open_eeg_bench.default_configs.backbones import biot
    from open_eeg_bench.default_configs.datasets import arithmetic_zyma2019
    from open_eeg_bench.finetuning import LoRA
    from open_eeg_bench.head import FlattenHead
    from open_eeg_bench.training import RidgeProbingTraining

    with pytest.raises(ValueError, match="Frozen"):
        Experiment(
            backbone=biot(),
            head=FlattenHead(),
            finetuning=LoRA(),
            dataset=arithmetic_zyma2019(),
            training=RidgeProbingTraining(),
        )


def test_ridge_rejects_training_required_modules():
    """Backbones with training_required_modules are incompatible with ridge."""
    from open_eeg_bench.default_configs.datasets import arithmetic_zyma2019
    from open_eeg_bench.default_configs.backbones import biot
    from open_eeg_bench.head import FlattenHead
    from open_eeg_bench.training import RidgeProbingTraining

    bb = biot().model_copy(update={"training_required_modules": ["some_module"]})
    with pytest.raises(ValueError, match="training_required_modules"):
        Experiment(
            backbone=bb,
            head=FlattenHead(),
            finetuning=Frozen(),
            dataset=arithmetic_zyma2019(),
            training=RidgeProbingTraining(),
            seed=0,
        )


def test_ridge_rejects_training_required_parameters():
    """Backbones with training_required_parameters are incompatible with ridge."""
    from open_eeg_bench.default_configs.datasets import arithmetic_zyma2019
    from open_eeg_bench.default_configs.backbones import biot
    from open_eeg_bench.head import FlattenHead
    from open_eeg_bench.training import RidgeProbingTraining

    bb = biot().model_copy(update={"training_required_parameters": ["some_param"]})
    with pytest.raises(ValueError, match="training_required_parameters"):
        Experiment(
            backbone=bb,
            head=FlattenHead(),
            finetuning=Frozen(),
            dataset=arithmetic_zyma2019(),
            training=RidgeProbingTraining(),
            seed=0,
        )


def test_ia3_rejects_training_required_parameters():
    """IA3 cannot train top-level Parameters and must reject non-empty list."""
    from open_eeg_bench.default_configs.datasets import arithmetic_zyma2019
    from open_eeg_bench.default_configs.backbones import biot
    from open_eeg_bench.finetuning import IA3

    bb = biot().model_copy(update={"training_required_parameters": ["some_param"]})
    with pytest.raises(ValueError, match="training_required_parameters"):
        Experiment(
            backbone=bb,
            finetuning=IA3(),
            dataset=arithmetic_zyma2019(),
            seed=0,
        )


def test_lora_accepts_training_required_parameters():
    """LoRA forwards training_required_parameters to PEFT target_parameters."""
    from open_eeg_bench.default_configs.datasets import arithmetic_zyma2019
    from open_eeg_bench.default_configs.backbones import biot
    from open_eeg_bench.finetuning import LoRA

    bb = biot().model_copy(update={"training_required_parameters": ["some_param"]})
    exp = Experiment(
        backbone=bb,
        finetuning=LoRA(),
        dataset=arithmetic_zyma2019(),
        seed=0,
    )
    assert exp.backbone.training_required_parameters == ["some_param"]



def test_ridge_valid_combination_accepted():
    """ridge + FlattenHead + Frozen + clean backbone + seed=0 must be accepted."""
    from open_eeg_bench.default_configs.backbones import cbramod
    from open_eeg_bench.default_configs.datasets import arithmetic_zyma2019
    from open_eeg_bench.head import FlattenHead
    from open_eeg_bench.training import RidgeProbingTraining

    exp = Experiment(
        backbone=cbramod(),
        head=FlattenHead(),
        finetuning=Frozen(),
        dataset=arithmetic_zyma2019(),
        training=RidgeProbingTraining(),
        seed=0,
    )
    assert exp.training.kind == "ridge"
    assert exp.head.kind == "flatten"
    assert exp.seed == 0


def test_make_all_experiments_ridge_probe_one_per_seed():
    """ridge_probe deduplicates heads but keeps every seed (different projections)."""
    from open_eeg_bench.default_configs.experiments import make_all_experiments

    exps = make_all_experiments(
        datasets=["arithmetic_zyma2019"],
        heads=["linear_head", "mlp_head"],      # should be ignored for ridge_probe
        finetuning_strategies=["ridge_probe"],
        n_seeds=3,
    )
    assert len(exps) == 3   # 1 dataset × 3 seeds × (heads dedup → 1)
    assert {e.seed for e in exps} == {0, 1, 2}
    for e in exps:
        assert e.training.kind == "ridge"
        assert e.head.kind == "flatten"
        assert e.finetuning.kind == "frozen"


def test_make_all_experiments_mixed_strategies():
    """ridge_probe + frozen generate distinct experiments, both varying over seeds."""
    from open_eeg_bench.default_configs.experiments import make_all_experiments

    exps = make_all_experiments(
        datasets=["arithmetic_zyma2019"],
        heads=["linear_head"],
        finetuning_strategies=["frozen", "ridge_probe"],
        n_seeds=3,
    )
    # 3 seeds × 1 head × frozen + 3 seeds × ridge = 6
    assert len(exps) == 6
    ridge_exps = [e for e in exps if e.training.kind == "ridge"]
    sgd_exps = [e for e in exps if e.training.kind == "sgd"]
    assert len(ridge_exps) == 3
    assert len(sgd_exps) == 3
    assert {e.seed for e in ridge_exps} == {0, 1, 2}
    assert {e.seed for e in sgd_exps} == {0, 1, 2}
