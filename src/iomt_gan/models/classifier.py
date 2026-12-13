from __future__ import annotations

import torch.nn as nn


def make_norm(kind: str, width: int) -> nn.Module | None:
    """Normalisation used by both the MLP baseline and the GAN discriminator trunk."""
    if kind in (None, "none"):
        return None
    if kind == "layer":
        return nn.LayerNorm(width)
    if kind == "batch":
        return nn.BatchNorm1d(width)
    raise ValueError(f"Unknown norm: {kind}")


class MLP(nn.Module):
    def __init__(
        self,
        n_features: int,
        n_classes: int,
        hidden: list[int],
        dropout: float = 0.0,
        out_activation: nn.Module | None = None,
        norm: str = "none",
        encoder: nn.Module | None = None,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        size = n_features
        if encoder is not None:
            layers.append(encoder)
            size = encoder.out_features
        for width in hidden:
            layers.append(nn.Linear(size, width))
            block_norm = make_norm(norm, width)
            if block_norm is not None:
                layers.append(block_norm)
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            size = width
        layers.append(nn.Linear(size, n_classes))
        if out_activation is not None:
            layers.append(out_activation)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
