"""Regression-target loss shape: guard against the degenerate MSE broadcast.

See issue #42. A windowed regression target is a scalar per sample, so the
collated batch target is shape ``(B,)`` while the regression model output is
``(B, 1)``. The default ``MSELoss`` then *broadcasts* ``(B, 1)`` against
``(B,)`` to ``(B, B)`` and averages ``B**2`` pairwise differences instead of
the ``B`` element-wise ones — a silent, degenerate training objective.

The fix gives the target a trailing dimension inside the regression learner's
loss so the comparison is element-wise.
"""

import warnings

import torch
import torch.nn as nn

from open_eeg_bench.training import Training


def _build_regressor():
    """Build a regression learner (n_classes=None) on a tiny dummy module."""
    val_set = torch.utils.data.TensorDataset(
        torch.zeros(4, 4), torch.zeros(4)
    )
    learner = Training(device="cpu").build_learner(
        model=nn.Linear(4, 1),
        callbacks=[],
        n_classes=None,
        val_set=val_set,
        verbose=0,
    )
    learner.initialize()
    return learner


def test_regression_loss_is_elementwise_not_broadcast():
    """get_loss on (B,1) pred vs (B,) target must be element-wise MSE."""
    learner = _build_regressor()
    y_pred = torch.zeros(8, 1)
    y_true = torch.arange(8, dtype=torch.float32)  # shape (B,)

    with warnings.catch_warnings():
        # The broadcasting UserWarning must NOT fire.
        warnings.simplefilter("error")
        loss = learner.get_loss(y_pred, y_true)

    # Element-wise MSE of (0 - y_true)**2 == mean(y_true**2).
    expected = (y_true**2).mean()
    assert torch.isclose(loss, expected), (
        f"loss={float(loss)} (broadcast MSE over B*B pairs) "
        f"!= element-wise {float(expected)}"
    )


def test_regression_loss_matches_2d_target():
    """A (B,) target must give the same loss as an already-(B,1) target."""
    learner = _build_regressor()
    torch.manual_seed(0)
    y_pred = torch.randn(8, 1)
    y_true = torch.randn(8)

    loss_1d = learner.get_loss(y_pred, y_true)
    loss_2d = learner.get_loss(y_pred, y_true.reshape(8, 1))
    assert torch.isclose(loss_1d, loss_2d)
