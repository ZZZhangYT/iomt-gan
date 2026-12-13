"""The two training modules of the GAN detector.

Each module is fully controlled by one switch, so the ablation can remove one at a time:
    use_module_a -> minority-aware training (MAT): class-balanced sampling + focal classification loss
    use_module_b -> stabilized adversarial learning (SAL): spectral normalisation + minibatch deviation + generator EMA
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import spectral_norm


def focal_loss(logits: torch.Tensor, target: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    """Module A: focus the classification head on hard, usually minority, samples."""
    ce = F.cross_entropy(logits, target, reduction="none")
    return ((1.0 - torch.exp(-ce)) ** gamma * ce).mean()


class ClassBalancedSampler:
    """Module A: draw each class with equal probability, independent of its frequency."""

    def __init__(self, y: torch.Tensor):
        self.pools = [torch.nonzero(y == c).view(-1) for c in torch.unique(y)]

    def sample(self, n: int, device: torch.device) -> torch.Tensor:
        chosen = torch.randint(len(self.pools), (n,))
        out = torch.empty(n, dtype=torch.long)
        for c, pool in enumerate(self.pools):
            mask = chosen == c
            out[mask] = pool[torch.randint(len(pool), (int(mask.sum()),))]
        return out.to(device)


def maybe_spectral(layer: nn.Linear, enabled: bool) -> nn.Module:
    """Module B: limit the discriminator's Lipschitz constant."""
    return spectral_norm(layer) if enabled else layer


def remove_spectral_norm(model: nn.Module) -> nn.Module:
    """Freeze normalised weights for deployment, so inference has no power-iteration cost."""
    for module in model.modules():
        if parametrize.is_parametrized(module, "weight"):
            parametrize.remove_parametrizations(module, "weight", leave_parametrized=True)
    return model


def minibatch_std(features: torch.Tensor) -> torch.Tensor:
    """Module B: give the critic a batch-diversity signal against mode collapse."""
    return features.std(dim=0, unbiased=False).mean().expand(features.size(0), 1)


@torch.no_grad()
def update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    """Module B: an exponential moving average gives a steadier generator."""
    for target, source in zip(ema.parameters(), model.parameters()):
        target.mul_(decay).add_(source, alpha=1.0 - decay)
