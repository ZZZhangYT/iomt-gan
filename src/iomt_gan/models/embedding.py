"""Piecewise-linear encoding of numeric features.

Several CICIoMT2024 flow features carry their class information in a small set of discrete values
rather than in their magnitude: DDoS and DoS packets share the same median inter-arrival time and
differ only in which of about one hundred distinct values occurs. A smooth multilayer perceptron
cannot represent such interleaved thin bands, whereas an axis-aligned tree splits them directly.
Encoding each feature against quantile bin edges gives the network the same resolution while
keeping the mapping piecewise linear, so gradients, and therefore the WGAN-GP gradient penalty,
stay well defined. The encoding follows the piecewise-linear embedding of Gorishniy et al. (2022).

Bin edges are estimated on training rows only, so the encoder adds no information from the
validation or test split.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def quantile_edges(X: np.ndarray, n_bins: int) -> list[np.ndarray]:
    """Deduplicated quantile edges per column. A constant column yields no components."""
    edges = []
    for column in range(X.shape[1]):
        unique = np.unique(np.quantile(X[:, column], np.linspace(0.0, 1.0, n_bins + 1)))
        edges.append(unique if len(unique) >= 2 else np.empty(0, dtype=unique.dtype))
    return edges


class PiecewiseLinearEncoder(nn.Module):
    """Concatenate the raw features with their piecewise-linear bin coordinates.

    For a feature with edges $e_0<\\dots<e_T$, component $t$ is
    $\\mathrm{clamp}((x-e_t)/(e_{t+1}-e_t),0,1)$: it is 0 below bin $t$, rises linearly across it
    and saturates at 1 above it. The module holds no trainable parameters.
    """

    def __init__(self, n_features: int, edges: list[np.ndarray]):
        super().__init__()
        self.n_features = n_features
        lo, width, index = [], [], []
        for column, e in enumerate(edges):
            if len(e) < 2:
                continue
            lo.append(e[:-1])
            width.append(np.maximum(np.diff(e), 1e-9))
            index.append(np.full(len(e) - 1, column))
        cat = lambda parts, dtype: torch.as_tensor(np.concatenate(parts) if parts else np.empty(0), dtype=dtype)
        self.register_buffer("lo", cat(lo, torch.float32))
        self.register_buffer("width", cat(width, torch.float32))
        self.register_buffer("index", cat(index, torch.long))
        self.out_features = n_features + len(self.index)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if len(self.index) == 0:
            return x
        bins = ((x[:, self.index] - self.lo) / self.width).clamp(0.0, 1.0)
        return torch.cat([x, bins], dim=1)

    def extra_repr(self) -> str:
        return f"n_features={self.n_features}, components={len(self.index)}"


def make_encoder(cfg: dict, X_train: np.ndarray, feature_names: list[str] | None = None) -> nn.Module | None:
    """Build the input encoder named in `cfg["classifier"]`, fitted on training rows only.

    `embedding_only` and `embedding_exclude` restrict the encoding to, or remove it from, named
    features. They exist for the mechanism analysis (E5) and are absent from the frozen config,
    so the encoders of every other experiment encode all features.
    """
    c = cfg["classifier"]
    kind = c.get("embedding", "none")
    if kind in (None, "none"):
        return None
    if kind != "ple":
        raise ValueError(f"Unknown embedding: {kind}")
    edges = quantile_edges(X_train, c["embedding_bins"])
    only, exclude = c.get("embedding_only"), c.get("embedding_exclude")
    if only or exclude:
        if feature_names is None:
            raise ValueError("Restricting the encoding to named features needs the feature names")
        unknown = set(only or []) | set(exclude or [])
        unknown -= set(feature_names)
        if unknown:
            raise ValueError(f"Unknown features in the encoding restriction: {sorted(unknown)}")
        keep = lambda name: (name in only) if only else (name not in exclude)
        edges = [e if keep(name) else np.empty(0, dtype=e.dtype) for name, e in zip(feature_names, edges)]
    return PiecewiseLinearEncoder(X_train.shape[1], edges)
