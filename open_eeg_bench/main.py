from __future__ import annotations

"""High-level benchmarking entry point.

``benchmark()`` is the simplest way to evaluate an EEG foundation model.
It accepts plain Python types (strings, dicts, lists) and returns a
:class:`~pandas.DataFrame` with one row per (dataset, finetuning) combination.
"""

from typing import TYPE_CHECKING
from pathlib import Path
import logging
from typing import Any

if TYPE_CHECKING:
    import pandas as pd
    from torch import nn

from open_eeg_bench.experiment import run_many, Experiment
from open_eeg_bench.default_configs.experiments import make_all_experiments
from open_eeg_bench.backbone import PretrainedBackbone

log = logging.getLogger(__name__)


def benchmark(
    model_cls: type["nn.Module"] | str,
    *,
    hub_repo: str | None = None,
    hub_revision: str | None = None,
    checkpoint_url: str | None = None,
    checkpoint_path: str | None = None,
    model_kwargs: dict[str, Any] | None = None,
    peft_target_modules: list[str] | None = None,
    head_module_name: str = "final_layer",
    peft_ff_modules: list[str] | None = None,
    normalization: Any | None = None,
    datasets: list[str] | None = None,
    heads: list[str] | None = None,
    finetuning_strategies: list[str] | None = None,
    n_seeds: int = 3,
    infra: dict[str, Any] | None = None,
    max_workers: int = 256,
    device: str = "cpu",
    collect_all: bool = True,
    only_return_configs: bool = False,
) -> "pd.DataFrame"|list[Experiment]:
    """Benchmark an EEG model on multiple datasets and finetuning strategies.

    This is the main entry point for evaluating a new model. All config
    classes are created internally — you only need plain Python types.

    Parameters
    ----------
    model_cls : type["nn.Module"] | str
        The model class or its dotted import path (string),
        e.g. ``"braindecode.models.BIOT"``.
    hub_repo : str, optional
        HuggingFace Hub repo ID for pretrained weights.
    hub_revision : str, optional
        Commit of ``hub_repo``, so that later uploads do not change your results.
    checkpoint_url : str, optional
        Direct URL to pretrained weights.
    checkpoint_path : str, optional
        Local path to pretrained weights.
    model_kwargs : dict, optional
        Keyword arguments forwarded to the model constructor.
    peft_target_modules : list[str], optional
        Module names to target for PEFT adapters (LoRA, etc.).
        Not needed when only using ``"frozen"`` finetuning.
    head_module_name : str
        Name of the classification head module (default: ``"final_layer"``).
    peft_ff_modules : list[str], optional
        Feedforward module names for IA3 adapter.
    normalization : Normalization, optional
        Post-window normalization to apply to each data window.
    datasets : list[str], optional
        Dataset names to evaluate on. If ``None``, uses all datasets.
        Valid names: ``"arithmetic_zyma2019"``, ``"bcic2a"``,
        ``"bcic2020_3"``, ``"physionet"``, ``"chbmit"``, ``"faced"``,
        ``"isruc_sleep"``, ``"mdd_mumtaz2016"``, ``"seed_v"``,
        ``"seed_vig"``, ``"tuab"``, ``"tuev"``.
    finetuning_strategies : list[str], optional
        Finetuning strategy names. If ``None``, uses ``["frozen"]``
        (linear probing). Valid names: ``"frozen"``, ``"ridge_probe"``,
        ``"lora"``, ``"ia3"``, ``"adalora"``, ``"dora"``, ``"oft"``,
        ``"full_finetune"``, ``"two_stages"``.
        ``"ridge_probe"`` performs closed-form ridge regression linear
        probing with no gradient-based training; regularization strength
        is selected automatically from a fixed grid using the validation set.
    heads : list[str], optional
        Head names to evaluate. If ``None``, uses ``["linear_head"]``.
        Valid names: ``"linear_head"``, ``"mlp_head"``, ``"original_head"``.
        Ignored for ``"ridge_probe"`` (which always uses ``FlattenHead``
        by definition).
    n_seeds : int
        Number of random seeds for initialization of the heads and new layers.
    infra : dict, optional
        Infrastructure config passed to each experiment's ``infra`` field.
        Controls caching and execution. Example::

            {"folder": "./results"}                     # local, cached
            {"folder": "./results", "cluster": "slurm"} # SLURM submission
    max_workers : int
        Maximum number of SLURM jobs running at the same time (maps to
        ``--array=...%max_workers``). Only effective with ``cluster="slurm"``.
    device : str
        Device to run the experiments on (e.g. ``"cuda"`` or ``"cpu"``). 
        Passed to the training config.
    collect_all: bool
        If True, collect results for all experiments regardless of status.
        If False, only collect results for experiments with status "completed".
    only_return_configs : bool
        If ``True``, returns the list of experiment configs instead of running them.
        You can later run the experiments with ``open_eeg_bench.experiment.run_many()``.

    Returns
    -------
    pd.DataFrame | list[Experiment]
        Results with one row per (dataset, finetuning) combination.
        Columns include the test metric (``test_balanced_accuracy`` or
        ``test_r2``), adapter statistics, and ``error`` if the run failed.
        If ``only_return_configs=True``, returns the list of experiment configs instead.

    Examples
    --------
    Minimal — linear probing on all datasets::

        from open_eeg_bench import benchmark

        results = benchmark(
            model_cls="my_package.MyModel",
            checkpoint_url="https://my-weights.pth",
        )

    Pick specific datasets and add LoRA::

        results = benchmark(
            model_cls="my_package.MyModel",
            checkpoint_url="https://my-weights.pth",
            peft_target_modules=["encoder.linear1", "encoder.linear2"],
            datasets=["arithmetic_zyma2019", "bcic2a"],
            finetuning_strategies=["frozen", "lora"],
        )
    """
    if not isinstance(model_cls, str):
        # Convert class to its dotted import path string:
        model_cls = f"{model_cls.__module__}.{model_cls.__name__}"
    
    infra = dict(infra or {})
    if "folder" not in infra:
        infra["folder"] = Path("~/.cache/exca/").expanduser()
        log.warning("No infra.folder provided — using default %s", infra["folder"])
        print(infra)

    # Create the backbone config with the provided model
    backbone_kwargs = dict(
        model_cls=model_cls,
        hub_repo=hub_repo,
        hub_revision=hub_revision,
        checkpoint_url=checkpoint_url,
        checkpoint_path=checkpoint_path,
        model_kwargs=model_kwargs or {},
        peft_target_modules=peft_target_modules or [],
        head_module_name=head_module_name,
        peft_ff_modules=peft_ff_modules or [],
    )
    if normalization is not None:
        backbone_kwargs["normalization"] = normalization
    backbone = PretrainedBackbone.model_validate(backbone_kwargs)

    # Create all experiment configs (dataset x head x finetuning x seed combinations)
    experiments = make_all_experiments(
        datasets=datasets,
        heads=heads,
        finetuning_strategies=finetuning_strategies,
        n_seeds=n_seeds,
    )

    # Replace the placeholder backbone with our actual backbone in each experiment
    # Same for the infra config if provided
    overrides = {"backbone": backbone, "training": {"device": device}}
    if infra is not None:
        overrides.update({"infra": infra})
    experiments = [exp.infra.clone_obj(overrides) for exp in experiments]

    if only_return_configs:
        return experiments

    return run_many(experiments, max_workers=max_workers, collect_all=collect_all)
