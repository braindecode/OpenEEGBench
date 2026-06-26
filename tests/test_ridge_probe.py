"""Numerical and integration tests for streaming ridge probe."""

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from open_eeg_bench.default_configs.datasets import ALL_DATASETS


@pytest.fixture
def classif_data():
    """Synthetic linearly separable data for classification."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    N, D, C = 500, 200, 3
    W_true = rng.standard_normal((D, C))
    X = rng.standard_normal((N, D)).astype(np.float32)
    logits = X @ W_true
    y = logits.argmax(axis=1).astype(np.int64)
    # Split 60/20/20
    i1, i2 = int(0.6 * N), int(0.8 * N)
    return {
        "train": (X[:i1], y[:i1]),
        "val":   (X[i1:i2], y[i1:i2]),
        "test":  (X[i2:], y[i2:]),
        "D": D, "C": C,
    }


def _loader(X, y, batch_size=32):
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=False)


def test_fit_streaming_ridge_matches_sklearn_classification(classif_data):
    """Streaming ridge predictions match a sklearn StandardScaler + Ridge pipeline.

    Random projection is no longer the probe's concern (it moved into the head),
    so this compares the bare ridge solve against sklearn on the raw features.
    """
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from open_eeg_bench.ridge_probe import _fit_streaming_ridge

    X_tr, y_tr = classif_data["train"]
    X_val, y_val = classif_data["val"]
    C = classif_data["C"]
    lam = 1.0

    out = _fit_streaming_ridge(
        model=nn.Identity(),
        train_loader=_loader(X_tr, y_tr),
        val_loader=_loader(X_val, y_val),
        n_classes=C,
        lambdas=[lam],
        device="cpu",
        class_weight=None,  # sklearn Ridge has no class_weight; disable to compare 1-to-1
    )

    ref = make_pipeline(StandardScaler(), Ridge(alpha=lam, fit_intercept=True))
    Y_oh = np.eye(C)[y_tr]
    ref.fit(X_tr, Y_oh)

    W = out["W"].cpu().numpy()
    b = out["bias"].cpu().numpy()
    pred_ours = X_tr @ W + b
    pred_ref = ref.predict(X_tr)
    np.testing.assert_allclose(pred_ours, pred_ref, atol=1e-4)


def test_fit_streaming_ridge_selects_best_lambda(classif_data):
    """λ sweep picks a valid index with populated val scores."""
    from open_eeg_bench.ridge_probe import _fit_streaming_ridge

    X_tr, y_tr = classif_data["train"]
    X_val, y_val = classif_data["val"]
    C = classif_data["C"]
    lambdas = [1e-2, 1.0, 1e2]

    out = _fit_streaming_ridge(
        model=nn.Identity(),
        train_loader=_loader(X_tr, y_tr),
        val_loader=_loader(X_val, y_val),
        n_classes=C,
        lambdas=lambdas,
        device="cpu",
    )
    assert out["best_lambda"] in lambdas
    assert set(out["val_scores"].keys()) == set(lambdas)
    # Should classify better than chance on separable data
    best_score = out["val_scores"][out["best_lambda"]]
    assert best_score > 1.0 / C


@pytest.fixture
def regression_data():
    """Synthetic linear regression data."""
    rng = np.random.default_rng(1)
    N, D = 500, 15
    w_true = rng.standard_normal((D, 1))
    X = rng.standard_normal((N, D)).astype(np.float32)
    y = (X @ w_true + 0.1 * rng.standard_normal((N, 1))).astype(np.float32).reshape(-1)
    i1, i2 = int(0.6 * N), int(0.8 * N)
    return {
        "train": (X[:i1], y[:i1]),
        "val":   (X[i1:i2], y[i1:i2]),
        "test":  (X[i2:], y[i2:]),
        "D": D,
    }


def test_fit_streaming_ridge_regression_matches_sklearn(regression_data):
    """Streaming ridge predictions match sklearn StandardScaler + Ridge."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from open_eeg_bench.ridge_probe import _fit_streaming_ridge

    X_tr, y_tr = regression_data["train"]
    X_val, y_val = regression_data["val"]
    lam = 0.5

    out = _fit_streaming_ridge(
        model=nn.Identity(),
        train_loader=_loader(X_tr, y_tr),
        val_loader=_loader(X_val, y_val),
        n_classes=None,   # regression
        lambdas=[lam],
        device="cpu",
    )

    ref = make_pipeline(StandardScaler(), Ridge(alpha=lam, fit_intercept=True))
    ref.fit(X_tr, y_tr.reshape(-1, 1))

    W = out["W"].cpu().numpy()
    b = out["bias"].cpu().numpy()
    pred_ours = (X_tr @ W + b).ravel()
    pred_ref = ref.predict(X_tr).ravel()
    np.testing.assert_allclose(pred_ours, pred_ref, atol=1e-4)
    # Val R² should be high on noise-free-ish synthetic data
    assert out["val_scores"][lam] > 0.9


@pytest.fixture
def imbalanced_classif_data():
    """Imbalanced binary classification: ~95% class 0, ~5% class 1.

    Both classes are linearly separable in feature space, so a class-aware
    classifier can recover the minority class; an unweighted ridge will
    collapse to predicting the majority class.
    """
    rng = np.random.default_rng(0)
    N, D = 4000, 20
    p_minority = 0.05
    y = (rng.random(N) < p_minority).astype(np.int64)
    # Class-conditional means separated along one direction.
    mu = np.zeros((2, D), dtype=np.float32)
    mu[1, 0] = 3.0
    X = (mu[y] + rng.standard_normal((N, D)).astype(np.float32))
    # Shuffle then split 60/20/20 (preserves the imbalance in each split).
    idx = rng.permutation(N)
    X, y = X[idx], y[idx]
    i1, i2 = int(0.6 * N), int(0.8 * N)
    return {
        "train": (X[:i1], y[:i1]),
        "val":   (X[i1:i2], y[i1:i2]),
        "test":  (X[i2:], y[i2:]),
        "C": 2,
    }


def test_balanced_class_weight_recovers_minority(imbalanced_classif_data):
    """On 95/5 imbalanced data, class_weight='balanced' beats unweighted on minority recall.

    Unweighted ridge minimizes squared error, which on heavily imbalanced data
    is dominated by the majority class — minority recall collapses near 0.
    Balanced weighting restores per-class equal contribution and the linearly
    separable signal becomes recoverable.
    """
    from open_eeg_bench.ridge_probe import StreamingRidgeProbeLearner

    X_tr, y_tr = imbalanced_classif_data["train"]
    X_val, y_val = imbalanced_classif_data["val"]
    X_te, y_te = imbalanced_classif_data["test"]
    C = imbalanced_classif_data["C"]

    train_set = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    val_set = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    test_set = TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y_te))

    def fit_predict(class_weight):
        learner = StreamingRidgeProbeLearner(
            feature_extractor=nn.Identity(),
            n_classes=C,
            batch_size=64,
            num_workers=0,
            device="cpu",
            lambdas=[1e-2, 1.0, 1e2],
            val_set=val_set,
            class_weight=class_weight,
            verbose=0,
        )
        learner.fit(train_set, y=None)
        return learner.predict(test_set)

    pred_unweighted = fit_predict(None)
    pred_balanced = fit_predict("balanced")

    minority = y_te == 1
    recall_unweighted = (pred_unweighted[minority] == 1).mean()
    recall_balanced = (pred_balanced[minority] == 1).mean()

    # Unweighted collapses to majority class — minority recall ~0.
    assert recall_unweighted < 0.2, f"unweighted minority recall too high: {recall_unweighted}"
    # Balanced recovers the linearly separable signal — minority recall well above chance.
    assert recall_balanced > 0.7, f"balanced minority recall too low: {recall_balanced}"


def test_balanced_class_weight_noop_when_classes_balanced(classif_data):
    """class_weight='balanced' on already-balanced classes must equal the unweighted fit.

    sklearn-style balanced weights are ``N / (n_classes * count[c])``: when every
    class has the same count, all weights equal 1 exactly, so weighted and
    unweighted accumulators produce identical W and bias.
    """
    from open_eeg_bench.ridge_probe import _fit_streaming_ridge

    X_tr, y_tr = classif_data["train"]
    X_val, y_val = classif_data["val"]
    C = classif_data["C"]
    # Trim the train set so each class appears exactly the same number of times.
    per_class = min(int((y_tr == c).sum()) for c in range(C))
    keep = np.concatenate([np.where(y_tr == c)[0][:per_class] for c in range(C)])
    X_tr_bal, y_tr_bal = X_tr[keep], y_tr[keep]
    common = dict(
        model=nn.Identity(),
        train_loader=_loader(X_tr_bal, y_tr_bal),
        val_loader=_loader(X_val, y_val),
        n_classes=C,
        lambdas=[1.0],
        device="cpu",
    )
    out_unw = _fit_streaming_ridge(**common, class_weight=None)
    out_bal = _fit_streaming_ridge(
        model=nn.Identity(),
        train_loader=_loader(X_tr_bal, y_tr_bal),
        val_loader=_loader(X_val, y_val),
        n_classes=C,
        lambdas=[1.0],
        device="cpu",
        class_weight="balanced",
    )
    torch.testing.assert_close(out_bal["W"], out_unw["W"])
    torch.testing.assert_close(out_bal["bias"], out_unw["bias"])


def test_fit_streaming_ridge_raises_on_nan_features(classif_data):
    """NaN features (e.g. from a buggy backbone) yield a clear error, not IndexError."""
    from open_eeg_bench.ridge_probe import _fit_streaming_ridge

    class NaNModel(nn.Module):
        def forward(self, x):
            # Emit NaN in one feature dim to mimic signal_jepa's divide-by-zero
            out = x.clone()
            out[:, 0] = float("nan")
            return out

    X_tr, y_tr = classif_data["train"]
    X_val, y_val = classif_data["val"]
    C = classif_data["C"]

    with pytest.raises(RuntimeError, match="NaN/Inf"):
        _fit_streaming_ridge(
            model=NaNModel(),
            train_loader=_loader(X_tr, y_tr),
            val_loader=_loader(X_val, y_val),
            n_classes=C,
            lambdas=[1.0],
            device="cpu",
        )


def test_learner_fit_predict_classification(classif_data):
    from open_eeg_bench.ridge_probe import StreamingRidgeProbeLearner

    X_tr, y_tr = classif_data["train"]
    X_val, y_val = classif_data["val"]
    X_te, y_te = classif_data["test"]
    C = classif_data["C"]

    val_set = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    train_set = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    test_set  = TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y_te))

    learner = StreamingRidgeProbeLearner(
        feature_extractor=nn.Identity(),
        n_classes=C,
        batch_size=32,
        num_workers=0,
        device="cpu",
        lambdas=[1e-2, 1.0, 1e2],
        val_set=val_set,
    )
    learner.fit(train_set, y=None)
    preds = learner.predict(test_set)
    assert preds.shape == (len(X_te),)
    assert preds.dtype in (np.int64, np.int32)
    # Accuracy above chance
    acc = (preds == y_te).mean()
    assert acc > 1.0 / C


def test_learner_fit_predict_regression(regression_data):
    from open_eeg_bench.ridge_probe import StreamingRidgeProbeLearner

    X_tr, y_tr = regression_data["train"]
    X_val, y_val = regression_data["val"]
    X_te, y_te = regression_data["test"]

    val_set   = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    train_set = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    test_set  = TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y_te))

    learner = StreamingRidgeProbeLearner(
        feature_extractor=nn.Identity(),
        n_classes=None,
        batch_size=32,
        num_workers=0,
        device="cpu",
        lambdas=None,
        val_set=val_set,
    )
    learner.fit(train_set, y=None)
    preds = learner.predict(test_set)
    assert preds.shape == (len(X_te), 1) or preds.shape == (len(X_te),)


def test_ridge_probe_consumes_flatten_head_projection(classif_data):
    """Integration: FlattenHead(max_features=k) caps the features upstream and
    the ridge probe fits on the k projected dims (lazy buffer materializes
    during accumulation). Replaces the old probe-level max_features tests."""
    from open_eeg_bench.head import FlattenHead
    from open_eeg_bench.ridge_probe import StreamingRidgeProbeLearner

    X_tr, y_tr = classif_data["train"]
    X_val, y_val = classif_data["val"]
    X_te, y_te = classif_data["test"]
    C, D = classif_data["C"], classif_data["D"]
    k = 64  # < D=200 → projection actually reduces

    class _Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Identity()

        def forward(self, x):
            return self.head(x)

    model = _Wrap()
    FlattenHead(max_features=k).apply(model, n_outputs=C, head_module_name="head", seed=0)

    val_set = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    train_set = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    test_set = TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y_te))

    learner = StreamingRidgeProbeLearner(
        feature_extractor=model,
        n_classes=C,
        batch_size=32,
        num_workers=0,
        device="cpu",
        lambdas=[1e-2, 1.0, 1e2],
        val_set=val_set,
    )
    learner.fit(train_set, y=None)
    assert learner._result["n_features"] == k  # ridge saw projected dims
    assert "projection" not in learner._result  # probe no longer owns projection
    preds = learner.predict(test_set)
    assert preds.shape == (len(X_te),)
    assert (preds == y_te).mean() > 1.0 / C  # above chance


def test_ridge_probe_flatten_head_passthrough_matches_baseline(classif_data):
    """FlattenHead(max_features >= D) is an identity passthrough: the ridge fit is
    identical to having no projection at all. Replaces the deleted probe-level
    test_max_features_noop_when_D_small."""
    from open_eeg_bench.head import FlattenHead
    from open_eeg_bench.ridge_probe import _fit_streaming_ridge

    X_tr, y_tr = classif_data["train"]
    X_val, y_val = classif_data["val"]
    C, D = classif_data["C"], classif_data["D"]

    class _Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Identity()

        def forward(self, x):
            return self.head(x)

    model = _Wrap()
    FlattenHead(max_features=D + 10).apply(  # cap above D → passthrough
        model, n_outputs=C, head_module_name="head", seed=0
    )

    common = dict(
        train_loader=_loader(X_tr, y_tr),
        val_loader=_loader(X_val, y_val),
        n_classes=C,
        lambdas=[1.0],
        device="cpu",
    )
    out_proj = _fit_streaming_ridge(model=model, **common)
    out_ref = _fit_streaming_ridge(model=nn.Identity(), **common)

    assert out_proj["n_features"] == D  # passthrough kept the full dimension
    torch.testing.assert_close(out_proj["W"], out_ref["W"])
    torch.testing.assert_close(out_proj["bias"], out_ref["bias"])


@pytest.mark.slow
@pytest.mark.parametrize("dataset_name", list(ALL_DATASETS.keys()))
def test_ridge_probe_end_to_end(dataset_name):
    """Full Experiment.run() with ridge_probe on CBraMod for each dataset.

    Skips datasets not already downloaded locally.
    """
    from pathlib import Path
    from open_eeg_bench.default_configs.backbones import cbramod
    from open_eeg_bench.experiment import Experiment
    from open_eeg_bench.finetuning import Frozen
    from open_eeg_bench.head import FlattenHead
    from open_eeg_bench.training import RidgeProbingTraining

    dataset_cfg = ALL_DATASETS[dataset_name]()

    cache_dir = f"datasets--{dataset_cfg.hf_id.replace('/', '--')}"
    cache_path = Path.home() / ".cache" / "huggingface" / "hub" / cache_dir
    if not cache_path.exists():
        pytest.skip(f"{dataset_cfg.hf_id} not downloaded locally")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    exp = Experiment(
        backbone=cbramod(),
        head=FlattenHead(),
        finetuning=Frozen(),
        dataset=dataset_cfg,
        training=RidgeProbingTraining(device=device, batch_size=32),
        seed=0,
    )
    result = exp.run()

    if dataset_cfg.n_classes is None:
        assert "test_r2" in result
    else:
        chance = 1.0 / dataset_cfg.n_classes
        assert "test_balanced_accuracy" in result
        assert result["test_balanced_accuracy"] > chance
