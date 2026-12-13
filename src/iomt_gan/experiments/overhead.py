"""E4 computational and packet overhead on one CPU thread."""
from __future__ import annotations

import os
import time

import numpy as np
import torch
import torch.nn as nn
from ..data.splits import get_split
from .detection import gbdt_node_count, make_forest, make_gbdt
from ..models.classifier import MLP
from ..models.embedding import make_encoder
from ..models.gan import Discriminator, Generator
from ..models.modules import remove_spectral_norm
from ..models.transmission import PayloadDecoder, PayloadEncoder
from ..security.channel import SecureChannel
from ..utils import set_seed


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_macs(model: nn.Module, *inputs: torch.Tensor) -> int:
    """Multiply-accumulate operations for one forward pass of a linear network."""
    total = [0]
    hooks = []

    def hook(module, _input, output):
        total[0] += module.weight.shape[0] * module.weight.shape[1] * output.shape[0]

    for module in model.modules():
        if isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(hook))
    with torch.no_grad():
        model(*inputs)
    for h in hooks:
        h.remove()
    return total[0]


def _latency(fn, reps: int, warmup: int) -> dict:
    for _ in range(warmup):
        fn()
    samples = np.empty(reps)
    for i in range(reps):
        start = time.perf_counter_ns()
        fn()
        samples[i] = (time.perf_counter_ns() - start) / 1000.0
    return {"median_us": float(np.median(samples)), "p95_us": float(np.percentile(samples, 95))}


def _model_row(name: str, model: nn.Module, inputs: tuple, reps: int, warmup: int) -> dict:
    model.eval()
    def forward():
        with torch.no_grad():
            model(*inputs)
    return {"component": name, "parameters": count_parameters(model), "macs": count_macs(model, *inputs), **_latency(forward, reps, warmup)}


def run_overhead(cfg: dict, dataset: str) -> dict:
    """Model cost does not depend on trained weights, so only the RF is fitted here."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        seed = cfg["project"]["dev_seed"]
        set_seed(seed)
        split = get_split(cfg, dataset, seed)
        ov, c, g = cfg["overhead"], cfg["classifier"], cfg["gan"]
        reps, warmup = ov["repetitions"], ov["warmup"]
        x = torch.as_tensor(split.X_test[:1])
        rows = []

        mlp = MLP(split.n_features, split.n_classes, c["hidden"], c["dropout"], norm=c.get("norm", "none"), encoder=make_encoder(cfg, split.X_train))
        rows.append(_model_row("MLP detector", mlp, (x,), reps, warmup))
        D = Discriminator(split.n_features, split.n_classes, g["d_hidden"], True, g.get("d_norm", "none"), make_encoder(cfg, split.X_train))
        rows.append(_model_row("Proposed detector", remove_spectral_norm(D.detector()), (x,), reps, warmup))
        G = Generator(g["noise_dim"], split.n_classes, split.n_features, g["g_hidden"])
        z, y = torch.randn(1, g["noise_dim"]), torch.zeros(1, dtype=torch.long)
        row = _model_row("Generator (training only)", G, (z, y), reps, warmup)
        rows.append(row)

        forest = make_forest(cfg, seed, n_jobs=1)
        forest.fit(split.X_train, split.y_train)
        sample = split.X_test[:1]
        rows.append(
            {
                "component": "RF detector",
                "parameters": int(sum(t.tree_.node_count for t in forest.estimators_)),
                "macs": None,
                **_latency(lambda: forest.predict_proba(sample), max(50, reps // 20), 5),
            }
        )

        boosted = make_gbdt(cfg, seed)
        boosted.fit(split.X_train, split.y_train)
        rows.append(
            {
                "component": "GBDT detector",
                "parameters": gbdt_node_count(boosted),
                "macs": None,
                **_latency(lambda: boosted.predict_proba(sample), max(50, reps // 20), 5),
            }
        )

        if dataset == "wustl":
            t = cfg["transmission"]
            x_dim, bits = split.bio["train"].shape[1], t["key_bits"]
            bio = torch.as_tensor(split.bio["test"][:1])
            key = torch.ones(1, bits)
            code = torch.zeros(1, t["code_dim"])
            rows.append(_model_row("Payload encoder", PayloadEncoder(x_dim, bits, t["code_dim"], t["hidden"]), (bio, key), reps, warmup))
            rows.append(_model_row("Payload decoder", PayloadDecoder(t["code_dim"], bits, x_dim, t["hidden"]), (code, key), reps, warmup))

            channel = SecureChannel(os.urandom(32))
            plain = bytes(4 * x_dim)
            coded = bytes(2 * t["code_dim"])
            counters = iter(range(1, 10**9))
            sealed = channel.seal(plain, 0)
            rows.append({"component": "AES-256-GCM seal (raw payload)", "parameters": None, "macs": None, **_latency(lambda: channel.seal(plain, next(counters)), reps, warmup)})
            rows.append({"component": "AES-256-GCM open (raw payload)", "parameters": None, "macs": None, **_latency(lambda: channel.open(sealed), reps, warmup)})
            rows.append({"component": "Neural key derivation (HKDF)", "parameters": None, "macs": None, **_latency(lambda: channel.neural_key(1, bits), reps, warmup)})
            packets = {
                "raw_payload_bytes": len(plain),
                "aes_only_packet_bytes": len(sealed),
                "coded_payload_bytes": len(coded),
                "proposed_packet_bytes": len(channel.seal(coded, next(counters))),
            }
        else:
            packets = {}
        return {"rows": rows, "packets": packets, "threads": 1}
    finally:
        torch.set_num_threads(previous)
