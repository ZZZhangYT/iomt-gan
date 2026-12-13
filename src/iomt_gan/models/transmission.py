"""Key-conditioned payload encoder and decoder.

This is an empirical obfuscation layer. It has no cryptographic proof, so confidentiality
and integrity claims belong to the AES-GCM layer in security/channel.py.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .classifier import MLP


class PayloadEncoder(nn.Module):
    def __init__(self, x_dim: int, key_bits: int, code_dim: int, hidden: list[int]):
        super().__init__()
        self.net = MLP(x_dim + key_bits, code_dim, hidden, out_activation=nn.Tanh())

    def forward(self, x: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, key], dim=1))


class PayloadDecoder(nn.Module):
    def __init__(self, code_dim: int, key_bits: int, x_dim: int, hidden: list[int]):
        super().__init__()
        self.net = MLP(code_dim + key_bits, x_dim, hidden)

    def forward(self, code: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([code, key], dim=1))


def quantise(code: torch.Tensor) -> torch.Tensor:
    """Map [-1, 1] to the uint16 values carried in a packet."""
    return torch.round((code.clamp(-1, 1) + 1.0) * 32767.5)


def dequantise(values: torch.Tensor) -> torch.Tensor:
    return values / 32767.5 - 1.0
