"""Conditional tabular GAN whose discriminator also performs attack detection."""
from __future__ import annotations

import copy

import torch
import torch.nn as nn

from .classifier import make_norm
from .modules import maybe_spectral, minibatch_std


class Generator(nn.Module):
    def __init__(self, noise_dim: int, n_classes: int, n_features: int, hidden: list[int]):
        super().__init__()
        self.noise_dim = noise_dim
        self.embedding = nn.Embedding(n_classes, noise_dim)
        layers: list[nn.Module] = []
        size = noise_dim * 2
        for width in hidden:
            layers += [nn.Linear(size, width), nn.LayerNorm(width), nn.LeakyReLU(0.2)]
            size = width
        self.net = nn.Sequential(*layers, nn.Linear(size, n_features))

    def forward(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, self.embedding(y)], dim=1))


class Discriminator(nn.Module):
    """Shared trunk, conditional critic head and classification head."""

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        hidden: list[int],
        use_module_b: bool,
        norm: str = "none",
        encoder: nn.Module | None = None,
    ):
        super().__init__()
        self.use_module_b = use_module_b
        layers: list[nn.Module] = []
        size = n_features
        if encoder is not None:
            # Part of the trunk, so detector() carries it into the deployed model.
            layers.append(encoder)
            size = encoder.out_features
        for width in hidden:
            layers.append(maybe_spectral(nn.Linear(size, width), use_module_b))
            # LayerNorm is the normalisation recommended for WGAN-GP critics; batch statistics
            # would break the per-sample gradient penalty.
            trunk_norm = make_norm(norm, width)
            if trunk_norm is not None:
                layers.append(trunk_norm)
            layers.append(nn.LeakyReLU(0.2))
            size = width
        self.trunk = nn.Sequential(*layers)
        critic_input = size + (1 if use_module_b else 0)
        self.critic = maybe_spectral(nn.Linear(critic_input, 1), use_module_b)
        self.projection = nn.Embedding(n_classes, critic_input)
        self.classifier = nn.Linear(size, n_classes)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        critic_features = torch.cat([h, minibatch_std(h)], dim=1) if self.use_module_b else h
        score = self.critic(critic_features).view(-1)
        score = score + (self.projection(y) * critic_features).sum(dim=1)
        return score, self.classifier(h)

    def detector(self) -> "Detector":
        return Detector(copy.deepcopy(self.trunk), copy.deepcopy(self.classifier))


class Detector(nn.Module):
    """Deployed detection path. It needs no generator and no batch statistics."""

    def __init__(self, trunk: nn.Module, classifier: nn.Module):
        super().__init__()
        self.trunk = trunk
        self.classifier = classifier

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.trunk(x))
