"""Classification / regression head configurations.

A Head replaces the backbone's final layer with a new one suited to the
downstream task.  ``OriginalHead`` keeps the model's built-in head.

Every head except ``OriginalHead`` flattens its input and can optionally insert
a non-trainable Gaussian random projection right after the flatten via
``max_features``: when the flattened dimension exceeds ``max_features`` it is
randomly projected down to ``max_features`` (otherwise the projection is an
identity passthrough). This caps the feature dimension fed to the downstream
layer — in particular it replaces the ridge probe's old feature-capping step.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    import torch.nn as nn

log = logging.getLogger(__name__)


def _projection_layer(max_features: int | None, seed: int | None):
    """Return a LazyGaussianRandomProjection, or None when max_features is None."""
    if max_features is None:
        return None
    from open_eeg_bench.head_utils import LazyGaussianRandomProjection

    return LazyGaussianRandomProjection(max_features, random_state=seed)


class LinearHead(BaseModel):
    """Replace the head with a single linear layer."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["linear"] = "linear"
    max_features: int | None = 5000

    def apply(
        self, model, n_outputs: int, head_module_name: str, seed: int | None = None
    ) -> None:
        import torch.nn as nn

        layers: list = [nn.Flatten(1)]
        proj = _projection_layer(self.max_features, seed)
        if proj is not None:
            layers.append(proj)
        layers.append(nn.LazyLinear(n_outputs))
        setattr(model, head_module_name, nn.Sequential(*layers))
        log.info(
            "Replaced '%s' with LinearHead (n_outputs=%d, max_features=%s)",
            head_module_name,
            n_outputs,
            self.max_features,
        )


class MLPHead(BaseModel):
    """Replace the head with a two-layer MLP."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["mlp"] = "mlp"
    hidden_dim: int = 256
    dropout: float = 0.5
    max_features: int | None = 5000

    def apply(
        self, model, n_outputs: int, head_module_name: str, seed: int | None = None
    ) -> None:
        import torch.nn as nn

        layers: list = [nn.Flatten(1)]
        proj = _projection_layer(self.max_features, seed)
        if proj is not None:
            layers.append(proj)
        layers.extend(
            [
                nn.LazyLinear(self.hidden_dim),
                nn.ELU(),
                nn.Dropout(p=self.dropout),
                nn.Linear(self.hidden_dim, n_outputs),
            ]
        )
        setattr(model, head_module_name, nn.Sequential(*layers))
        log.info(
            "Replaced '%s' with MLPHead (hidden=%d, dropout=%.2f, max_features=%s)",
            head_module_name,
            self.hidden_dim,
            self.dropout,
            self.max_features,
        )


class OriginalHead(BaseModel):
    """Keep the backbone's original head unchanged."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["original"] = "original"

    def apply(
        self,
        model: nn.Module,
        n_outputs: int,
        head_module_name: str,
        seed: int | None = None,
    ) -> None:
        log.info("Keeping original head '%s'", head_module_name)


class FlattenHead(BaseModel):
    """Replace the head with a flatten (+ optional projection). Ridge probing only."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["flatten"] = "flatten"
    max_features: int | None = 5000

    def apply(
        self, model, n_outputs: int, head_module_name: str, seed: int | None = None
    ) -> None:
        import torch.nn as nn

        proj = _projection_layer(self.max_features, seed)
        if proj is None:
            new_head = nn.Flatten(1)
        else:
            new_head = nn.Sequential(nn.Flatten(1), proj)
        setattr(model, head_module_name, new_head)
        log.info(
            "Replaced '%s' with FlattenHead (max_features=%s)",
            head_module_name,
            self.max_features,
        )


Head = Annotated[
    Union[LinearHead, MLPHead, OriginalHead, FlattenHead],
    Field(discriminator="kind"),
]
