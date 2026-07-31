"""Lazy random-projection head utilities.

A :class:`LazyGaussianRandomProjection` caps the feature dimension at
``n_components`` via a Gaussian random projection, packaged as a lazy
:class:`torch.nn.Module`: the input dimension (``n_features``) is inferred from
the first forward, exactly like :class:`torch.nn.LazyLinear`. The projection
matrix is a (non-trainable) buffer rather than a learnable parameter.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.nn.modules.lazy import LazyModuleMixin
from torch.nn.parameter import UninitializedBuffer


def _make_projection_matrix(
    n_features: int,
    n_components: int,
    seed: int | None,
    device: str | torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a (n_components, n_features) Gaussian random projection matrix.

    Uses sklearn's ``GaussianRandomProjection._make_random_matrix`` directly so
    that scaling matches scikit-learn exactly (entries ~ N(0, 1/n_components)).
    The private method is called on purpose: ``fit`` requires a numpy array of
    real data, which we don't have at this stage (only the feature dimension).
    """
    from sklearn.random_projection import GaussianRandomProjection

    rp = GaussianRandomProjection(n_components=n_components, random_state=seed)
    P = rp._make_random_matrix(n_components, n_features)
    return torch.from_numpy(np.asarray(P)).to(device=device, dtype=dtype)


class LazyGaussianRandomProjection(LazyModuleMixin, nn.Module):
    """Gaussian random projection that caps the feature dimension lazily.

    The source dimension is inferred from ``input.shape[-1]`` on the first
    forward (like :class:`torch.nn.LazyLinear`), at which point
    ``projection_matrix`` is materialized:

    * if ``n_features > n_components``: a ``(n_components, n_features)`` Gaussian
      random matrix (entries ~ ``N(0, 1 / n_components)``, drawn via sklearn so
      it is bit-identical for a given ``random_state``). ``forward`` then maps
      ``(B, n_features) → (B, n_components)``.
    * if ``n_features <= n_components``: an **identity** matrix, i.e. a no-op
      passthrough that leaves the features unchanged. This mirrors the ridge
      probe's old behavior of skipping the projection when the feature
      dimension is already at or below the cap (no expansion, no random mixing).
      The identity is stored in full (a ``(n_features, n_features)`` buffer) so
      the module round-trips through ``state_dict`` like any materialized lazy
      module; this costs ``n_features²`` elements when not reducing.

    Args:
        n_components: maximum projection dimension (the feature cap).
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
                if self.n_features <= self.n_components:
                    # No reduction possible: store identity → passthrough.
                    self.projection_matrix.materialize(
                        (self.n_features, self.n_features)
                    )
                    self.projection_matrix.copy_(
                        torch.eye(
                            self.n_features,
                            device=self.projection_matrix.device,
                            dtype=self.projection_matrix.dtype,
                        )
                    )
                else:
                    self.projection_matrix.materialize(
                        (self.n_components, self.n_features)
                    )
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
