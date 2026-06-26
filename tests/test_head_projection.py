"""Tests for the max_features random-projection layer inserted into heads."""

import pytest
import torch
import torch.nn as nn

from open_eeg_bench.head import FlattenHead, LinearHead, MLPHead, OriginalHead
from open_eeg_bench.head_utils import LazyGaussianRandomProjection


def _apply(head, n_outputs=3, seed=0):
    """Apply a head onto a bare nn.Module and return the inserted head module."""
    model = nn.Module()
    head.apply(model, n_outputs, "head", seed=seed)
    return model.head


# ----------------------------- FlattenHead ---------------------------------

def test_flatten_head_max_features_reduces_dim():
    """FlattenHead(max_features=k) projects the flattened features down to k."""
    head_mod = _apply(FlattenHead(max_features=10))
    x = torch.randn(4, 8, 5)  # flattened D = 40 > 10
    out = head_mod(x)
    assert out.shape == (4, 10)
    assert any(isinstance(m, LazyGaussianRandomProjection) for m in head_mod)


def test_flatten_head_none_is_bare_flatten():
    """max_features=None → plain nn.Flatten, no projection."""
    head_mod = _apply(FlattenHead(max_features=None))
    assert isinstance(head_mod, nn.Flatten)


def test_flatten_head_default_is_5000():
    """FlattenHead defaults to max_features=5000 (preserves ridge behavior)."""
    assert FlattenHead().max_features == 5000


@pytest.mark.parametrize(
    "head_factory",
    [
        lambda: FlattenHead(max_features=10),
        lambda: LinearHead(max_features=10),
        lambda: MLPHead(hidden_dim=7, max_features=10),
    ],
    ids=["flatten", "linear", "mlp"],
)
def test_head_seed_determinism(head_factory):
    """Same seed → identical projection matrix; different seed → different.
    Holds for every head that supports max_features."""

    def proj(seed):
        head_mod = _apply(head_factory(), seed=seed)
        head_mod(torch.randn(4, 8, 5))  # materialize (D=40 > 10)
        lgrp = next(m for m in head_mod if isinstance(m, LazyGaussianRandomProjection))
        return lgrp.projection_matrix.clone()

    p0a, p0b, p42 = proj(0), proj(0), proj(42)
    torch.testing.assert_close(p0a, p0b)
    assert not torch.allclose(p0a, p42)


# ----------------------------- LinearHead ----------------------------------

def test_linear_head_max_features_inserts_projection_before_linear():
    head_mod = _apply(LinearHead(max_features=10), n_outputs=3)
    x = torch.randn(4, 8, 5)  # D = 40 > 10
    out = head_mod(x)
    assert out.shape == (4, 3)
    assert any(isinstance(m, LazyGaussianRandomProjection) for m in head_mod)


def test_linear_head_none_no_projection():
    head_mod = _apply(LinearHead(max_features=None), n_outputs=3)
    assert not any(isinstance(m, LazyGaussianRandomProjection) for m in head_mod)


# ----------------------------- MLPHead -------------------------------------

def test_mlp_head_max_features_inserts_projection():
    head_mod = _apply(MLPHead(hidden_dim=7, max_features=10), n_outputs=3)
    x = torch.randn(4, 8, 5)  # D = 40 > 10
    out = head_mod(x)
    assert out.shape == (4, 3)
    assert any(isinstance(m, LazyGaussianRandomProjection) for m in head_mod)


# ----------------------------- OriginalHead --------------------------------

def test_original_head_rejects_max_features():
    """OriginalHead has no projection: max_features must be forbidden."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        OriginalHead(max_features=10)


# ------------------- lazy-buffer materialization lifecycle -----------------

class _PassthroughModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Identity()

    def forward(self, x):
        return self.head(x)


def test_initialize_lazy_modules_materializes_projection_buffer():
    """Experiment._initialize_lazy_modules must materialize the head's projection
    buffer even when no UninitializedParameter is present (FlattenHead has no
    LazyLinear after the projection)."""
    from open_eeg_bench.experiment import Experiment

    model = _PassthroughModel()
    FlattenHead(max_features=10).apply(model, n_outputs=3, head_module_name="head", seed=0)
    lgrp = next(m for m in model.head if isinstance(m, LazyGaussianRandomProjection))
    assert lgrp.has_uninitialized_params()  # not yet materialized

    # dummy (1, n_chans, n_times) → flatten → 4*5 = 20 > 10 → reduces
    Experiment._initialize_lazy_modules(model, {"n_chans": 4, "n_times": 5})

    assert not lgrp.has_uninitialized_params()  # materialized by the dummy forward
