"""Lazy random-projection head utilities.

A :class:`LazyGaussianRandomProjection` mirrors scikit-learn's
:class:`~sklearn.random_projection.GaussianRandomProjection` but is packaged as
a lazy :class:`torch.nn.Module`: the input dimension (``n_features``) is inferred
from the first forward, exactly like :class:`torch.nn.LazyLinear`. The projection
matrix is a (non-trainable) buffer rather than a learnable parameter.
"""

import warnings

import torch
import torch.nn as nn
from torch.nn.modules.lazy import LazyModuleMixin
from torch.nn.parameter import UninitializedBuffer

from open_eeg_bench.ridge_probe import _make_projection_matrix


class LazyGaussianRandomProjection(LazyModuleMixin, nn.Module):
    """Gaussian random projection with a lazily-inferred input dimension.

    Mirrors :class:`sklearn.random_projection.GaussianRandomProjection`: the
    projection matrix entries are drawn from ``N(0, 1 / n_components)`` (via
    sklearn, so the matrix is bit-identical for a given ``random_state``). The
    source dimension is inferred from ``input.shape[-1]`` on the first forward,
    at which point ``projection_matrix`` is materialized to shape
    ``(n_components, n_features)``.

    Args:
        n_components: target projection dimension.
        random_state: integer seed for the projection matrix (``None`` draws a
            fresh matrix each time, like sklearn's default).
        device, dtype: factory kwargs for the materialized buffer, following the
            :class:`torch.nn.LazyLinear` convention.
    """

    projection_matrix: UninitializedBuffer

    def __init__(
        self,
        n_components: int,
        *,
        random_state=None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.n_components = n_components
        self.random_state = random_state
        self.n_features = 0
        self.register_buffer(
            "projection_matrix",
            UninitializedBuffer(device=device, dtype=dtype),
        )

    def initialize_parameters(self, input) -> None:  # type: ignore[override]
        """Infer ``n_features`` from the input and materialize the matrix."""
        if self.has_uninitialized_params():
            with torch.no_grad():
                self.n_features = input.shape[-1]
                if self.n_components > self.n_features:
                    warnings.warn(
                        "The number of components is higher than the number of "
                        f"features: n_features < n_components "
                        f"({self.n_features} < {self.n_components}). The "
                        "dimensionality of the problem will not be reduced.",
                    )
                self.projection_matrix.materialize((self.n_components, self.n_features))
                P = _make_projection_matrix(
                    n_features=self.n_features,
                    n_components=self.n_components,
                    seed=self.random_state,
                    device=self.projection_matrix.device,
                    dtype=self.projection_matrix.dtype,
                )
                self.projection_matrix.copy_(P)

    def forward(self, input):
        return input @ self.projection_matrix.T
