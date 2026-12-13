"""Training for the proposed GAN, its ablations and the WGAN-GP baseline."""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ..models.gan import Discriminator, Generator
from ..models.modules import ClassBalancedSampler, focal_loss, update_ema


@dataclass(frozen=True)
class GanVariant:
    use_module_a: bool
    use_module_b: bool
    classification_head: bool
    use_embedding: bool = True


WGAN_GP = GanVariant(False, False, False)
PROPOSED = GanVariant(True, True, True)
NO_MODULE_A = GanVariant(False, True, True)
NO_MODULE_B = GanVariant(True, False, True)
NO_EMBEDDING = GanVariant(True, True, True, use_embedding=False)


def _gradient_penalty(D: Discriminator, real: torch.Tensor, fake: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    alpha = torch.rand(real.size(0), 1, device=real.device)
    mixed = (alpha * real + (1.0 - alpha) * fake).requires_grad_(True)
    score, _ = D(mixed, y)
    grad = torch.autograd.grad(score.sum(), mixed, create_graph=True)[0]
    return ((grad.norm(2, dim=1) - 1.0) ** 2).mean()


def train_gan(
    X: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    cfg: dict,
    focal_gamma: float,
    variant: GanVariant,
    device: torch.device,
    encoder: torch.nn.Module | None = None,
) -> tuple[Generator, Discriminator, dict]:
    X_all = torch.as_tensor(X)
    y_all = torch.as_tensor(y, dtype=torch.long)
    # The generator emits raw standardised features; only the critic side encodes them.
    G = Generator(cfg["noise_dim"], n_classes, X.shape[1], cfg["g_hidden"]).to(device)
    D = Discriminator(X.shape[1], n_classes, cfg["d_hidden"], variant.use_module_b, cfg.get("d_norm", "none"), encoder).to(device)
    G_ema = copy.deepcopy(G).eval()
    opt_g = torch.optim.Adam(G.parameters(), lr=cfg["lr_g"], betas=tuple(cfg["betas"]))
    opt_d = torch.optim.Adam(D.parameters(), lr=cfg["lr_d"], betas=tuple(cfg["betas"]))
    sampler = ClassBalancedSampler(y_all) if variant.use_module_a else None
    bs = cfg["batch_size"]

    def draw() -> tuple[torch.Tensor, torch.Tensor]:
        idx = sampler.sample(bs, device).cpu() if sampler else torch.randint(len(X_all), (bs,))
        return X_all[idx].to(device), y_all[idx].to(device)

    def classification(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return focal_loss(logits, target, focal_gamma) if variant.use_module_a else F.cross_entropy(logits, target)

    history = []
    for step in range(cfg["iterations"]):
        for _ in range(cfg["n_critic"]):
            real, label = draw()
            with torch.no_grad():
                fake = G(torch.randn(bs, cfg["noise_dim"], device=device), label)
            score_real, logits = D(real, label)
            score_fake, _ = D(fake, label)
            wasserstein = score_fake.mean() - score_real.mean()
            loss_d = wasserstein + cfg["gp_weight"] * _gradient_penalty(D, real, fake, label)
            if variant.classification_head:
                loss_d = loss_d + cfg["lambda_cls"] * classification(logits, label)
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()

        _, label = draw()
        fake = G(torch.randn(bs, cfg["noise_dim"], device=device), label)
        score_fake, logits = D(fake, label)
        loss_g = -score_fake.mean()
        if variant.classification_head:
            loss_g = loss_g + cfg["lambda_cls"] * classification(logits, label)
        opt_g.zero_grad()
        loss_g.backward()
        opt_g.step()

        if variant.use_module_b:
            update_ema(G_ema, G, cfg["ema_decay"])
        if step % max(1, cfg["iterations"] // 50) == 0 or step == cfg["iterations"] - 1:
            history.append({"step": step, "wasserstein": float(wasserstein.detach()), "loss_g": float(loss_g.detach())})

    return (G_ema if variant.use_module_b else G), D, {"history": history}


def augmentation_counts(y: np.ndarray, target_ratio: float, floor_ratio: float = 0.0) -> dict[int, int]:
    """Number of synthetic rows per class. Every augmentation method uses the same counts.

    `floor_ratio` adds synthetic rows for every class, including the majority ones, expressed as a
    fraction of the largest class. Without it a class that is already the largest receives none,
    so augmentation cannot help a confusable pair of majority classes.
    """
    labels, counts = np.unique(y, return_counts=True)
    largest = int(counts.max())
    target = int(largest * target_ratio)
    floor = int(largest * floor_ratio)
    return {int(c): max(0, target - int(n), floor) for c, n in zip(labels, counts)}


@torch.no_grad()
def sample_synthetic(
    G: Generator,
    counts: dict[int, int],
    clip: float,
    device: torch.device,
    batch_size: int = 4096,
    filter_fn=None,
    max_attempts: int = 8,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Draw the requested rows per class, optionally keeping only rows that pass `filter_fn`.

    `filter_fn(X, label) -> bool mask` rejects samples that the discriminator's classification head
    does not place in the requested class, so a mode-collapsed or mislabelled row is not added to
    the training set. Rejected draws are retried up to `max_attempts` rounds per class.
    """
    G.eval()
    X_out, y_out, stats = [], [], {"requested": 0, "drawn": 0, "kept": 0}
    for label, n in counts.items():
        stats["requested"] += n
        kept, rejected_rounds = 0, 0
        # `max_attempts` bounds consecutive rounds that yield nothing, not the total number of
        # rounds, so an unfiltered request always returns exactly the rows it asked for.
        while kept < n and rejected_rounds < max_attempts:
            size = min(batch_size, n - kept) if filter_fn is None else min(batch_size, max(n - kept, 256))
            z = torch.randn(size, G.noise_dim, device=device)
            y = torch.full((size,), label, dtype=torch.long, device=device)
            X_batch = G(z, y).clamp(-clip, clip)
            stats["drawn"] += size
            if filter_fn is not None:
                X_batch = X_batch[filter_fn(X_batch, label)]
            X_batch = X_batch[: n - kept]
            if len(X_batch) == 0:
                rejected_rounds += 1
                continue
            rejected_rounds = 0
            X_out.append(X_batch.cpu().numpy())
            y_out.append(np.full(len(X_batch), label, dtype=np.int64))
            kept += len(X_batch)
        stats["kept"] += kept
    if not X_out:
        return np.empty((0, 0), np.float32), np.empty(0, np.int64), stats
    return np.concatenate(X_out), np.concatenate(y_out), stats
