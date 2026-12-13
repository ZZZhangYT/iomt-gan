"""E3 secure transmission evaluation on normal-traffic biometric payloads."""
from __future__ import annotations

import hashlib

import numpy as np
import torch
from cryptography.exceptions import InvalidTag

from ..config import get_path
from ..data.splits import get_split
from ..models.transmission import dequantise, quantise
from ..security.channel import HEADER, TAG_BYTES, ReplayGuard, SecureChannel
from ..training.transmission import train_eavesdropper, train_payload_codec
from ..utils import get_device, set_seed

E3_METHODS = ["proposed", "autoencoder"]


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _keys(channel: SecureChannel, start: int, n: int, bits: int) -> np.ndarray:
    if bits == 0:
        return np.empty((n, 0), np.float32)
    return np.stack([channel.neural_key(start + i, bits) for i in range(n)])


@torch.no_grad()
def _encode(encoder, X: np.ndarray, K: np.ndarray, device) -> np.ndarray:
    """Return the quantised uint16 code that is placed in each packet."""
    code = encoder(torch.as_tensor(X, device=device), torch.as_tensor(K, device=device))
    return quantise(code).cpu().numpy().astype(np.uint16)


@torch.no_grad()
def _decode(decoder, values: np.ndarray, K: np.ndarray, device) -> np.ndarray:
    v = dequantise(torch.as_tensor(values.astype(np.float32), device=device))
    return decoder(v, torch.as_tensor(K, device=device)).cpu().numpy()


@torch.no_grad()
def _attack_input(values: np.ndarray, device) -> np.ndarray:
    return dequantise(torch.as_tensor(values.astype(np.float32), device=device)).cpu().numpy()


def _packet_tests(channel: SecureChannel, Q: np.ndarray, start: int, trials: int, rng: np.random.Generator) -> dict:
    """End-to-end AEAD round trip, one-bit tampering and replay."""
    received = []
    for i, row in enumerate(Q):
        counter, body = channel.open(channel.seal(row.astype(">u2").tobytes(), start + i))
        assert counter == start + i
        received.append(np.frombuffer(body, ">u2"))
    packet_size = HEADER.size + 2 * Q.shape[1] + TAG_BYTES

    rejected = 0
    n = min(trials, len(Q))
    for i in range(n):
        packet = bytearray(channel.seal(Q[i].astype(">u2").tobytes(), start + len(Q) + i))
        bit = int(rng.integers(len(packet) * 8))
        packet[bit // 8] ^= 1 << (bit % 8)
        try:
            channel.open(bytes(packet))
        except InvalidTag:
            rejected += 1

    guard = ReplayGuard()
    accepted_first = sum(guard.accept(start + i) for i in range(n))
    replays_rejected = sum(not guard.accept(start + i) for i in range(n))
    return {
        "received": np.stack(received).astype(np.uint16),
        "packet_bytes": packet_size,
        "tamper_trials": n,
        "tamper_rejection_rate": rejected / n,
        "first_delivery_accept_rate": accepted_first / n,
        "replay_rejection_rate": replays_rejected / n,
    }


def run_transmission(cfg: dict, dataset: str, method: str, seed: int) -> dict:
    if dataset != "wustl":
        raise ValueError("E3 uses the WUSTL biometric payload")
    if method not in E3_METHODS:
        raise ValueError(f"Unknown method: {method}")
    set_seed(seed)
    device = get_device(cfg)
    c = cfg["transmission"]
    bio = get_split(cfg, dataset, seed).bio
    keyed = method == "proposed"
    bits = c["key_bits"] if keyed else 0
    encoder, decoder, info = train_payload_codec(bio["train"], bio["val"], c, device, keyed)

    # Deterministic keys are for reproducible evaluation only. Deployments need a random key.
    master = hashlib.sha256(f"evaluation-only-{seed}".encode()).digest()
    channel = SecureChannel(master)
    wrong_channel = SecureChannel(hashlib.sha256(f"wrong-key-{seed}".encode()).digest())
    n_tr, n_va, n_te = len(bio["train"]), len(bio["val"]), len(bio["test"])
    K_tr, K_va = _keys(channel, 0, n_tr, bits), _keys(channel, n_tr, n_va, bits)
    K_te = _keys(channel, n_tr + n_va, n_te, bits)

    Q_tr = _encode(encoder, bio["train"], K_tr, device)
    Q_va = _encode(encoder, bio["val"], K_va, device)
    Q_te = _encode(encoder, bio["test"], K_te, device)

    rng = np.random.default_rng(seed)
    packets = _packet_tests(channel, Q_te, n_tr + n_va, c["tamper_trials"], rng)
    assert np.array_equal(packets["received"], Q_te), "AEAD round trip changed the payload"
    X_bob = _decode(decoder, packets["received"], K_te, device)

    eve = train_eavesdropper(_attack_input(Q_tr, device), bio["train"], _attack_input(Q_va, device), bio["val"], c, device)
    with torch.no_grad():
        X_eve = eve(torch.as_tensor(_attack_input(Q_te, device), device=device)).cpu().numpy()

    X = bio["test"]
    mean_guess = np.zeros_like(X)   # the training mean is zero after standardisation
    per_feature_bob = np.sqrt(np.mean(((X_bob - X) * bio["std"]) ** 2, axis=0))
    per_feature_eve = np.sqrt(np.mean(((X_eve - X) * bio["std"]) ** 2, axis=0))
    result = {
        "bob_rmse_standardised": _rmse(X_bob, X),
        "bob_rmse_by_feature": dict(zip(bio["names"], map(float, per_feature_bob))),
        "eve_rmse_standardised": _rmse(X_eve, X),
        "eve_rmse_by_feature": dict(zip(bio["names"], map(float, per_feature_eve))),
        "mean_guess_rmse_standardised": _rmse(mean_guess, X),
        "eve_to_mean_guess_ratio": _rmse(X_eve, X) / _rmse(mean_guess, X),
        "plain_payload_bytes": 4 * X.shape[1],
        "code_payload_bytes": 2 * c["code_dim"],
        "packet_bytes": packets["packet_bytes"],
        "tamper_trials": packets["tamper_trials"],
        "tamper_rejection_rate": packets["tamper_rejection_rate"],
        "first_delivery_accept_rate": packets["first_delivery_accept_rate"],
        "replay_rejection_rate": packets["replay_rejection_rate"],
        "training": info,
    }
    if keyed:
        K_wrong = _keys(wrong_channel, n_tr + n_va, n_te, bits)
        result["wrong_key_rmse_standardised"] = _rmse(_decode(decoder, Q_te, K_wrong, device), X)

    name = "Heart_rate" if "Heart_rate" in bio["names"] else bio["names"][0]
    j = bio["names"].index(name)
    n = min(c["trace_points"], n_te)
    scale = lambda v: (v[:n, j] * bio["std"][j] + bio["mean"][j]).round(4).tolist()
    result["trace"] = {"feature": name, "true": scale(X), "bob": scale(X_bob), "eve": scale(X_eve)}

    if cfg["project"]["save_checkpoints"]:
        path = get_path(cfg, "results") / "checkpoints" / "transmission" / method / f"seed_{seed}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"encoder": encoder.state_dict(), "decoder": decoder.state_dict()}, path)
    return result
