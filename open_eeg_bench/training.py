"""Training configuration.

Maps to skorch / braindecode EEGClassifier parameters: optimizer,
scheduler, early stopping, checkpointing, and logging.
"""

from __future__ import annotations

from typing import ClassVar, Literal, TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from skorch.callbacks import Callback


class _BaseCallbackConfig(BaseModel):
    """Base for all callback configs."""

    model_config = ConfigDict(extra="forbid")
    enabled: bool = False

    def _build_callback(self) -> "Callback":
        raise NotImplementedError

    def build_callbacks(self) -> list["Callback"]:
        """Build skorch callbacks from config."""
        if not self.enabled:
            return []
        return [self._build_callback()]


class EarlyStopping(_BaseCallbackConfig):
    enabled: bool = True
    patience: int = 10
    monitor: str = "valid_loss"
    lower_is_better: bool = True

    def _build_callback(self):
        from skorch.callbacks import EarlyStopping as SkorchEarlyStopping

        return SkorchEarlyStopping(
            monitor=self.monitor,
            patience=self.patience,
            lower_is_better=self.lower_is_better,
        )


class Checkpoint(_BaseCallbackConfig):
    monitor: str = "valid_acc"
    lower_is_better: bool = False

    def _build_callback(self):
        from skorch.callbacks import Checkpoint

        return Checkpoint(
            monitor=self.monitor,
            f_params="best_model.pt",
            lower_is_better=self.lower_is_better,
        )


class WandbConfig(_BaseCallbackConfig):
    project: str = "open-eeg-bench"
    entity: str | None = None

    def _build_callback(self):
        from skorch.callbacks import WandbLogger
        import wandb

        wandb_run = wandb.init(project=self.project, entity=self.entity)
        return WandbLogger(wandb_run=wandb_run, save_model=False)


def _aligned_target_eeg_regressor():
    """Build an ``EEGRegressor`` subclass that aligns the target's trailing
    dimension to the model output before computing the loss.

    Windowed regression targets are scalar-per-sample, so the collated batch
    target has shape ``(B,)`` while the regression model output is ``(B, 1)``.
    The default ``MSELoss`` would otherwise *broadcast* ``(B, 1)`` against
    ``(B,)`` to ``(B, B)`` and average over ``B**2`` pairwise differences
    instead of the ``B`` element-wise ones — a silent, degenerate objective.
    That broadcast loss equals the true element-wise MSE *plus*
    ``2 * cov(pred, target)``, i.e. it actively penalises prediction/target
    correlation, which wrecks regression training. See issue #42.

    The subclass is built lazily so importing this module stays cheap (no
    eager ``torch`` / ``braindecode`` import), consistent with the rest of the
    package.
    """
    from braindecode import EEGRegressor
    from skorch.utils import to_tensor

    class _AlignedTargetEEGRegressor(EEGRegressor):
        def get_loss(self, y_pred, y_true, *args, **kwargs):
            y_true = to_tensor(y_true, device=self.device)
            # Scalar regression target (B,) -> (B, 1) to match output (B, 1).
            if y_pred.dim() == 2 and y_pred.size(1) == 1 and y_true.dim() == 1:
                y_true = y_true.unsqueeze(1)
            return super().get_loss(y_pred, y_true, *args, **kwargs)

    return _AlignedTargetEEGRegressor


class Training(BaseModel):
    """Training hyper-parameters and callback settings."""

    model_config = ConfigDict(extra="forbid")
    _exclude_from_cls_uid: ClassVar[tuple[str, ...]] = ("device", "num_workers")
    kind: Literal["sgd"] = "sgd"

    max_epochs: int = 50
    lr: float = 5e-4
    gradient_clip_val: float | None = 1.0
    batch_size: int = 64
    num_workers: int = 0
    device: str = "cpu"

    # Scheduler
    use_scheduler: bool = True
    scheduler_warmup_epochs: int = 5
    scheduler_eta_min: float = 1e-6

    # Callbacks
    early_stopping: EarlyStopping = Field(default_factory=EarlyStopping)
    checkpoint: Checkpoint = Field(default_factory=Checkpoint)
    wandb: WandbConfig = Field(default_factory=WandbConfig)

    def build_callbacks(self, is_regression) -> list:
        """Build skorch callbacks from training config."""
        from skorch.callbacks import EpochScoring, GradientNormClipping, LRScheduler

        cbs = []

        # Scoring
        scoring, lower_is_better = (
            ("r2", True) if is_regression else ("balanced_accuracy", False)
        )
        cbs.append(
            EpochScoring(
                scoring,
                name="valid_score",
                lower_is_better=lower_is_better,
                on_train=False,
            )
        )
        cbs.append(
            EpochScoring(
                scoring,
                name="train_score",
                lower_is_better=lower_is_better,
                on_train=True,
            )
        )

        # Early stopping
        cbs.extend(self.early_stopping.build_callbacks())
        # Checkpointing
        cbs.extend(self.checkpoint.build_callbacks())
        # Logging
        cbs.extend(self.wandb.build_callbacks())

        # Gradient clipping
        if self.gradient_clip_val is not None:
            cbs.append(GradientNormClipping(gradient_clip_value=self.gradient_clip_val))

        # LR scheduler
        if self.use_scheduler:
            from torch.optim.lr_scheduler import CosineAnnealingLR

            cbs.append(
                LRScheduler(
                    policy=CosineAnnealingLR,
                    T_max=self.max_epochs,
                    eta_min=self.scheduler_eta_min,
                )
            )

        return cbs

    def build_learner(self, model, callbacks, n_classes, val_set, verbose=1, seed: int = 0):
        # seed: currently unused — SGD reproducibility comes from the torch
        # global seeded by Experiment.run() before this call. Accepted so all
        # training configs share the same `build_learner` signature.
        from torch.optim import AdamW
        from skorch.helper import predefined_split
        from braindecode import EEGClassifier

        is_regression = n_classes is None
        callbacks = list(callbacks)
        callbacks.extend(self.build_callbacks(is_regression))

        common_kwargs = dict(
            module=model,
            optimizer=AdamW,
            optimizer__lr=self.lr,
            train_split=predefined_split(val_set),
            max_epochs=self.max_epochs,
            batch_size=self.batch_size,
            device=self.device,
            callbacks=callbacks,
            verbose=verbose,
            iterator_train__num_workers=self.num_workers,
            iterator_valid__num_workers=self.num_workers,
        )

        if is_regression:
            learner = _aligned_target_eeg_regressor()(**common_kwargs)
        else:
            classes = list(range(n_classes))
            learner = EEGClassifier(classes=classes, **common_kwargs)

        return learner


class RidgeProbingTraining(BaseModel):
    """Closed-form ridge regression probing on frozen backbone features.

    Runs three streaming passes: accumulate sufficient statistics on train,
    select regularization strength on val, predict on test. No gradient-based
    training, no callbacks.

    Memory (peak, excluding backbone and per-batch activations)
    -----------------------------------------------------------
    When ``max_features`` caps the feature dimension at ``k``, peak memory
    during the fit is dominated by:

    * the projection matrix ``P`` of shape ``(k, D_orig)`` — roughly
      ``8 · k · D_orig`` bytes (depends on the backbone; zero when
      ``D_orig ≤ k``, no projection applied).
    * a fixed cost of **~48 · k²** bytes independent of backbone and dataset,
      from four persistent ``k×k`` float64 matrices (``X^T X``, centered cov,
      correlation, eigenvectors) plus the LAPACK workspace of ``torch.linalg.eigh``.

    Typical fixed-cost values (projection matrix not included):

    * ``max_features = 1_000``  → ~50 MB
    * ``max_features = 5_000``  → ~1.25 GB
    * ``max_features = 25_000`` → ~30 GB
    """

    model_config = ConfigDict(extra="forbid")
    _exclude_from_cls_uid: ClassVar[tuple[str, ...]] = ("device", "num_workers")

    kind: Literal["ridge"] = "ridge"
    batch_size: int = 64
    num_workers: int = 0
    device: str = "cpu"
    lambdas: list[float] | None = None  # None → use the learner's default fixed log-spaced grid
    max_features: int | None = 5000  # if set and D > max_features, Gaussian random-project to max_features
    class_weight: Literal["balanced"] | None = "balanced"  # "balanced" → sklearn-style per-class weights; None → unweighted
    dtype: Literal["float32", "float64"] = "float64"  # "float64" recommended for precision; use "float32" only if necessary (e.g. Apple MPS)

    def build_learner(self, model, callbacks, n_classes, val_set, verbose=1, seed: int = 0):
        from open_eeg_bench.ridge_probe import StreamingRidgeProbeLearner

        # callbacks ignored — no epochs, no early stopping
        return StreamingRidgeProbeLearner(
            feature_extractor=model,
            n_classes=n_classes,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            device=self.device,
            lambdas=self.lambdas,
            val_set=val_set,
            max_features=self.max_features,
            projection_seed=seed,
            class_weight=self.class_weight,
            dtype=self.dtype,
            verbose=verbose,
        )
