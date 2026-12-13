"""Supervised training with early stopping on validation macro PR-AUC."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from ..models.modules import focal_loss


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 8192) -> np.ndarray:
    model.eval()
    out = [
        F.softmax(model(torch.as_tensor(X[i : i + batch_size], device=device)), dim=1).cpu().numpy()
        for i in range(0, len(X), batch_size)
    ]
    return np.concatenate(out)


def train_classifier(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: dict,
    device: torch.device,
    use_focal: bool = False,
) -> tuple[nn.Module, dict]:
    model.to(device)
    X = torch.as_tensor(X_train, device=device)
    y = torch.as_tensor(y_train, dtype=torch.long, device=device)
    optimiser = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = _make_scheduler(optimiser, cfg)
    best_score, best_state, best_epoch, waited = -1.0, copy.deepcopy(model.state_dict()), 0, 0
    curve = []
    for epoch in range(cfg["max_epochs"]):
        model.train()
        order = torch.randperm(len(X), device=device)
        for start in range(0, len(X), cfg["batch_size"]):
            batch = order[start : start + cfg["batch_size"]]
            if len(batch) < 2:
                continue
            logits = model(X[batch])
            loss = focal_loss(logits, y[batch], cfg["focal_gamma"]) if use_focal else F.cross_entropy(logits, y[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        # Threshold-free, so a model predicting only the majority class can still show progress.
        proba = predict_proba(model, X_val, device)
        score = float(np.mean([average_precision_score(y_val == c, proba[:, c]) for c in np.unique(y_val)]))
        curve.append(score)
        if scheduler is not None:
            scheduler.step(score) if isinstance(scheduler, ReduceLROnPlateau) else scheduler.step()
        if score > best_score + 1e-5:
            best_score, best_state, best_epoch, waited = score, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            waited += 1
            if waited >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "best_val_macro_pr_auc": best_score, "val_curve": curve, "epochs_run": len(curve)}


def _make_scheduler(optimiser: torch.optim.Optimizer, cfg: dict):
    """Validation-driven or cosine decay. Selection still uses the best validation epoch."""
    kind = cfg.get("lr_schedule", "none")
    if kind in (None, "none"):
        return None
    if kind == "cosine":
        return CosineAnnealingLR(optimiser, T_max=cfg["max_epochs"], eta_min=cfg.get("min_lr", 0.0))
    if kind == "plateau":
        return ReduceLROnPlateau(optimiser, mode="max", factor=cfg.get("lr_factor", 0.5), patience=cfg.get("lr_patience", 3), min_lr=cfg.get("min_lr", 0.0))
    raise ValueError(f"Unknown lr_schedule: {kind}")
