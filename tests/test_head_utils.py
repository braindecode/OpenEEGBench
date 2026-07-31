"""Tests for lazy random-projection head utilities."""

import numpy as np
import torch


def test_lazy_projection_matches_sklearn_gaussian():
    """A first forward materializes a buffer bit-identical to sklearn's
    GaussianRandomProjection, and the projection equals its transform."""
    from sklearn.random_projection import GaussianRandomProjection

    from open_eeg_bench.head_utils import LazyGaussianRandomProjection

    torch.manual_seed(0)
    N, D, k = 50, 200, 16
    X = torch.randn(N, D, dtype=torch.float64)

    # sklearn reference: components_ and transform on the same X.
    rp = GaussianRandomProjection(n_components=k, random_state=0)
    Xt_ref = rp.fit_transform(X.numpy())

    proj = LazyGaussianRandomProjection(
        n_components=k, random_state=0, dtype=torch.float64
    )
    # Before the first forward the buffer is uninitialized.
    assert proj.has_uninitialized_params()

    Xt = proj(X)

    # After the first forward the buffer is materialized.
    assert not proj.has_uninitialized_params()
    assert Xt.shape == (N, k)
    assert proj.projection_matrix.shape == (k, D)
    np.testing.assert_allclose(proj.projection_matrix.numpy(), rp.components_)
    np.testing.assert_allclose(Xt.numpy(), Xt_ref)


def test_passthrough_when_n_components_geq_n_features():
    """When n_components >= input dim, the projection is a no-op identity
    passthrough — matching the ridge probe's old 'skip when D <= max_features'.
    No dimensionality expansion, no random matrix."""
    from open_eeg_bench.head_utils import LazyGaussianRandomProjection

    proj = LazyGaussianRandomProjection(n_components=8, random_state=0)
    X = torch.randn(4, 5)  # n_features=5 <= n_components=8 → passthrough
    out = proj(X)
    assert out.shape == (4, 5)  # dimension unchanged, NOT expanded to 8
    torch.testing.assert_close(out, X)  # exact identity passthrough
    assert not proj.has_uninitialized_params()


def test_state_dict_roundtrip_into_fresh_module():
    """The materialized matrix is a persistent buffer: saving it and loading it
    into a fresh (still-lazy) module materializes that module identically.

    This is why the matrix is an UninitializedBuffer rather than a plain
    attribute — it rides torch's lazy state_dict machinery like LazyLinear.
    """
    from open_eeg_bench.head_utils import LazyGaussianRandomProjection

    X = torch.randn(3, 10, dtype=torch.float64)
    src = LazyGaussianRandomProjection(
        n_components=4, random_state=0, dtype=torch.float64
    )
    y = src(X)  # materialize
    state = src.state_dict()
    assert "projection_matrix" in state  # persistent buffer

    # A fresh module with a different seed is still uninitialized until load.
    dst = LazyGaussianRandomProjection(
        n_components=4, random_state=999, dtype=torch.float64
    )
    assert dst.has_uninitialized_params()
    dst.load_state_dict(state)
    assert not dst.has_uninitialized_params()
    torch.testing.assert_close(dst(X), y)
