"""Adversarial payload training and the separate post-training eavesdropper."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.classifier import MLP
from ..models.transmission import PayloadDecoder, PayloadEncoder


def random_keys(n: int, bits: int, device: torch.device) -> torch.Tensor:
    return torch.randint(0, 2, (n, bits), device=device).float() * 2.0 - 1.0


def train_payload_codec(
    X_train: np.ndarray, X_val: np.ndarray, cfg: dict, device: torch.device, keyed: bool
) -> tuple[PayloadEncoder, PayloadDecoder, dict]:
    """keyed=True is the proposed layer; keyed=False is the ordinary autoencoder control."""
    x_dim, bits = X_train.shape[1], cfg["key_bits"] if keyed else 0
    X = torch.as_tensor(X_train, device=device)
    V = torch.as_tensor(X_val, device=device)
    encoder = PayloadEncoder(x_dim, bits, cfg["code_dim"], cfg["hidden"]).to(device)
    decoder = PayloadDecoder(cfg["code_dim"], bits, x_dim, cfg["hidden"]).to(device)
    eve = MLP(cfg["code_dim"], x_dim, cfg["eve_hidden"]).to(device)
    opt = torch.optim.Adam([*encoder.parameters(), *decoder.parameters()], lr=cfg["lr"])
    opt_eve = torch.optim.Adam(eve.parameters(), lr=cfg["lr"])
    best, best_states, history = float("inf"), None, []
    every = max(1, cfg["iterations"] // 40)

    for step in range(cfg["iterations"]):
        x = X[torch.randint(len(X), (cfg["batch_size"],), device=device)]
        key = random_keys(len(x), bits, device)
        if keyed:
            for _ in range(cfg["eve_steps"]):
                loss_eve = F.mse_loss(eve(encoder(x, key).detach()), x)
                opt_eve.zero_grad()
                loss_eve.backward()
                opt_eve.step()
        code = encoder(x, key)
        loss_rec = F.mse_loss(decoder(code, key), x)
        loss = cfg["lambda_rec"] * loss_rec
        # Warm-up stops the adversary from holding the codec at the mean-output plateau.
        if keyed and step >= cfg["warmup_iterations"]:
            eve_mse = F.mse_loss(eve(code), x)
            loss = loss - cfg["lambda_eve"] * torch.minimum(eve_mse, torch.tensor(cfg["tau"], device=device))
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % every == 0 or step == cfg["iterations"] - 1:
            with torch.no_grad():
                val_key = random_keys(len(V), bits, device)
                val_code = encoder(V, val_key)
                rec = float(F.mse_loss(decoder(val_code, val_key), V))
                eve_val = float(F.mse_loss(eve(val_code), V)) if keyed else float("nan")
            # Best model: accurate at Bob and no better than mean guessing at the inner Eve.
            score = rec + (cfg["lambda_eve"] * max(0.0, cfg["tau"] - eve_val) if keyed else 0.0)
            history.append({"step": step, "val_rec_mse": rec, "val_eve_mse": eve_val})
            if step >= cfg["warmup_iterations"] and score < best:
                best, best_states = score, (copy.deepcopy(encoder.state_dict()), copy.deepcopy(decoder.state_dict()))
    encoder.load_state_dict(best_states[0])
    decoder.load_state_dict(best_states[1])
    return encoder.eval(), decoder.eval(), {"history": history, "best_val_score": best}


def train_eavesdropper(
    C_train: np.ndarray, X_train: np.ndarray, C_val: np.ndarray, X_val: np.ndarray, cfg: dict, device: torch.device
) -> nn.Module:
    """A fresh known-plaintext attacker that sees codes and payloads but no key."""
    eve = MLP(C_train.shape[1], X_train.shape[1], cfg["eve_hidden"]).to(device)
    optimiser = torch.optim.Adam(eve.parameters(), lr=cfg["lr"])
    C, X = torch.as_tensor(C_train, device=device), torch.as_tensor(X_train, device=device)
    Cv, Xv = torch.as_tensor(C_val, device=device), torch.as_tensor(X_val, device=device)
    best, state, waited = float("inf"), copy.deepcopy(eve.state_dict()), 0
    for _ in range(cfg["attack_epochs"]):
        eve.train()
        order = torch.randperm(len(C), device=device)
        for start in range(0, len(C), cfg["batch_size"]):
            batch = order[start : start + cfg["batch_size"]]
            loss = F.mse_loss(eve(C[batch]), X[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        eve.eval()
        with torch.no_grad():
            val = float(F.mse_loss(eve(Cv), Xv))
        if val < best - 1e-5:
            best, state, waited = val, copy.deepcopy(eve.state_dict()), 0
        else:
            waited += 1
            if waited >= cfg["attack_patience"]:
                break
    eve.load_state_dict(state)
    return eve.eval()
