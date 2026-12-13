"""Detection metrics. Class index 0 is always the benign class."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, recall_score

BINARY_GRID = np.linspace(0.05, 0.95, 91)


def _as_decision(decision) -> dict:
    """Accept either a bare binary threshold or the full decision record."""
    if isinstance(decision, dict):
        return decision
    return {"threshold": decision, "logit_lambda": 0.0, "log_prior": None}


def predict_with_threshold(proba: np.ndarray, decision) -> np.ndarray:
    d = _as_decision(decision)
    if d.get("threshold") is not None and proba.shape[1] == 2:
        return (proba[:, 1] >= d["threshold"]).astype(np.int64)
    log_prior, lam = d.get("log_prior"), d.get("logit_lambda", 0.0)
    if lam and log_prior is not None:
        return (np.log(np.clip(proba, 1e-12, None)) + lam * np.asarray(log_prior)).argmax(axis=1)
    return proba.argmax(axis=1)


def select_threshold(y_val: np.ndarray, proba_val: np.ndarray) -> float | None:
    """Tune a binary decision threshold on validation data. Multiclass uses argmax."""
    if proba_val.shape[1] != 2:
        return None
    scores = [f1_score(y_val, proba_val[:, 1] >= t, average="macro", zero_division=0) for t in BINARY_GRID]
    return float(BINARY_GRID[int(np.argmax(scores))])


def select_decision(y_val: np.ndarray, proba_val: np.ndarray, prior: np.ndarray, lambdas) -> dict:
    """Choose the decision rule on validation data only.

    Two classes keep the threshold search of `select_threshold`. More than two classes use a single
    prior-adjustment weight, $\\hat{y}=\\arg\\max_c \\log p_c + \\lambda\\log\\pi_c$, where $\\pi$ is
    the class prior of the real training rows. This is the multiclass counterpart of the binary
    threshold: training on a rebalanced set moves the implicit prior away from the deployment one,
    and one weight chosen on validation data moves it back without retraining. $\\lambda=0$ recovers
    plain argmax.
    """
    if proba_val.shape[1] == 2:
        return {"threshold": select_threshold(y_val, proba_val), "logit_lambda": 0.0, "log_prior": None}
    log_prior = np.log(np.clip(np.asarray(prior, dtype=float), 1e-12, None))
    log_proba = np.log(np.clip(proba_val, 1e-12, None))
    best_lambda, best_score = 0.0, -1.0
    for lam in lambdas:
        pred = (log_proba + lam * log_prior).argmax(axis=1)
        score = f1_score(y_val, pred, average="macro", zero_division=0)
        if score > best_score:
            best_lambda, best_score = float(lam), score
    return {"threshold": None, "logit_lambda": best_lambda, "log_prior": log_prior.tolist()}


def detection_metrics(y: np.ndarray, proba: np.ndarray, decision, class_names: list[str]) -> dict:
    labels = list(range(len(class_names)))
    d = _as_decision(decision)
    pred = predict_with_threshold(proba, d)
    per_recall = recall_score(y, pred, labels=labels, average=None, zero_division=0)
    per_f1 = f1_score(y, pred, labels=labels, average=None, zero_division=0)
    ap = [average_precision_score(y == c, proba[:, c]) for c in labels if (y == c).any()]
    return {
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "macro_pr_auc": float(np.mean(ap)),
        "accuracy": float(accuracy_score(y, pred)),
        "false_alarm_rate": float(1.0 - per_recall[0]),
        "per_class_recall": dict(zip(class_names, map(float, per_recall))),
        "per_class_f1": dict(zip(class_names, map(float, per_f1))),
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        "threshold": d.get("threshold"),
        "logit_lambda": d.get("logit_lambda", 0.0),
    }
