"""E1 detection comparison and E2 ablation."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from ..config import get_path
from ..data.splits import Split, get_split
from ..evaluation.metrics import detection_metrics, select_decision
from ..models.classifier import MLP
from ..models.embedding import make_encoder
from ..models.modules import remove_spectral_norm
from ..training.classifier import predict_proba, train_classifier
from ..training.gan import (
    NO_EMBEDDING,
    NO_MODULE_A,
    NO_MODULE_B,
    PROPOSED,
    WGAN_GP,
    GanVariant,
    augmentation_counts,
    sample_synthetic,
    train_gan,
)
from ..utils import get_device, set_seed

E1_METHODS = ["rf", "gbdt", "mlp", "mlp_smote", "mlp_wgangp", "proposed"]
TREE_METHODS = ("rf", "gbdt")
E2_METHODS = ["no_module_a", "no_module_b", "no_embedding"]
_VARIANTS = {
    "proposed": PROPOSED,
    "no_module_a": NO_MODULE_A,
    "no_module_b": NO_MODULE_B,
    "no_embedding": NO_EMBEDDING,
}


def _merge(split: Split, X_extra: np.ndarray, y_extra: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic rows are added to the training data only."""
    if len(y_extra) == 0:
        return split.X_train, split.y_train
    return np.concatenate([split.X_train, X_extra]), np.concatenate([split.y_train, y_extra])


def make_forest(cfg: dict, seed: int, n_jobs: int) -> RandomForestClassifier:
    """The Random Forest baseline. `class_weight` is its counterpart to minority-aware training."""
    r = cfg["rf"]
    return RandomForestClassifier(
        r["n_estimators"],
        max_depth=r["max_depth"],
        min_samples_leaf=r.get("min_samples_leaf", 1),
        max_features=r.get("max_features", "sqrt"),
        class_weight=None if r.get("class_weight") in (None, "none") else r["class_weight"],
        n_jobs=n_jobs,
        random_state=seed,
    )


def make_gbdt(cfg: dict, seed: int) -> HistGradientBoostingClassifier:
    """Gradient-boosted trees, the strongest axis-aligned baseline.

    Its internal histogram binning plays the same role for the trees that the piecewise-linear
    encoding plays for the neural detectors, so it is the reference the encoding claim must be
    measured against. Early stopping is disabled so that, as with the Random Forest, the model
    size is a fixed tuned setting rather than a function of an internal held-out split.
    """
    b = cfg["gbdt"]
    return HistGradientBoostingClassifier(
        learning_rate=b["learning_rate"],
        max_iter=b["max_iter"],
        max_leaf_nodes=b["max_leaf_nodes"],
        min_samples_leaf=b["min_samples_leaf"],
        l2_regularization=b["l2_regularization"],
        max_bins=b["max_bins"],
        class_weight=None if b.get("class_weight") in (None, "none") else b["class_weight"],
        # Absent from the frozen config, so the default keeps the experiments reproducible while
        # the dev search can still switch it on to check that a fixed size is not a handicap.
        early_stopping=b.get("early_stopping", False),
        validation_fraction=b.get("validation_fraction", 0.1),
        n_iter_no_change=b.get("n_iter_no_change", 10),
        random_state=seed,
    )


def gbdt_node_count(model: HistGradientBoostingClassifier) -> int:
    """Total nodes over every boosting stage, the counterpart of the Random Forest node count."""
    return int(sum(predictor.nodes.shape[0] for stage in model._predictors for predictor in stage))


def _counts(cfg: dict, y: np.ndarray) -> dict[int, int]:
    a = cfg["augment"]
    return augmentation_counts(y, a["target_ratio"], a.get("floor_ratio", 0.0))


def _smote(cfg: dict, split: Split, seed: int) -> tuple[np.ndarray, np.ndarray]:
    counts = _counts(cfg, split.y_train)
    observed = np.bincount(split.y_train)
    strategy = {c: int(observed[c] + n) for c, n in counts.items() if n > 0}
    smallest = min(int(observed[c]) for c in strategy) if strategy else 2
    k = min(cfg["augment"]["smote_k"], max(1, smallest - 1))
    return SMOTE(sampling_strategy=strategy, k_neighbors=k, random_state=seed).fit_resample(split.X_train, split.y_train)


def _train_mlp(cfg: dict, split: Split, X: np.ndarray, y: np.ndarray, device: torch.device):
    c = cfg["classifier"]
    # The encoder is fitted on the real training rows, never on synthetic or held-out rows.
    model = MLP(
        split.n_features,
        split.n_classes,
        c["hidden"],
        c["dropout"],
        norm=c.get("norm", "none"),
        encoder=make_encoder(cfg, split.X_train, split.feature_names),
    )
    return train_classifier(model, X, y, split.X_val, split.y_val, c, device)


def _label_filter(D, confidence: float, device: torch.device):
    """Keep only synthetic rows that the trained classification head assigns to the requested class."""

    @torch.no_grad()
    def keep(X: torch.Tensor, label: int) -> torch.Tensor:
        proba = torch.softmax(D.classifier(D.trunk(X)), dim=1)
        return (proba.argmax(dim=1) == label) & (proba[:, label] >= confidence)

    return keep


def _gan_detector(cfg: dict, split: Split, variant: GanVariant, device: torch.device):
    c, g, a = cfg["classifier"], cfg["gan"], cfg["augment"]
    counts = _counts(cfg, split.y_train)
    encoder = make_encoder(cfg, split.X_train, split.feature_names) if variant.use_embedding else None
    G, D, info = train_gan(split.X_train, split.y_train, split.n_classes, g, c["focal_gamma"], variant, device, encoder)
    D.eval()
    confidence = a.get("filter_confidence", 0.0)
    # Filtering needs a trained classification head, so it belongs to the module A path only.
    use_filter = variant.use_module_a and variant.classification_head and confidence > 0.0
    X_extra, y_extra, stats = sample_synthetic(
        G,
        counts,
        cfg["data"]["preprocessing"]["clip"],
        device,
        filter_fn=_label_filter(D, confidence, device) if use_filter else None,
    )
    X, y = _merge(split, X_extra, y_extra)
    if variant.classification_head:
        # Spectral normalisation constrains the critic during GAN training. Keeping it while the
        # detector is fine-tuned would also cap the classifier, so it is frozen into the weights
        # first, exactly as in the deployed detector.
        detector = remove_spectral_norm(D.detector()) if cfg["gan"].get("freeze_spectral_norm", False) else D.detector()
        model, tr = train_classifier(detector, X, y, split.X_val, split.y_val, c, device, use_focal=variant.use_module_a)
    else:
        model, tr = _train_mlp(cfg, split, X, y, device)
    return model, {**tr, "gan_history": info["history"], "synthetic_rows": len(y_extra), "synthetic_sampling": stats}


def run_detection(cfg: dict, dataset: str, method: str, seed: int, evaluate_test: bool = True) -> dict:
    set_seed(seed)
    device = get_device(cfg)
    split = get_split(cfg, dataset, seed)
    started = time.perf_counter()
    model, training = None, {}

    if method in TREE_METHODS:
        tree = make_forest(cfg, seed, n_jobs=-1) if method == "rf" else make_gbdt(cfg, seed)
        tree.fit(split.X_train, split.y_train)
        proba_of = tree.predict_proba
    else:
        if method == "mlp":
            model, training = _train_mlp(cfg, split, split.X_train, split.y_train, device)
        elif method == "mlp_smote":
            X, y = _smote(cfg, split, seed)
            model, training = _train_mlp(cfg, split, X, y, device)
            training["synthetic_rows"] = len(y) - len(split.y_train)
        elif method == "mlp_wgangp":
            model, training = _gan_detector(cfg, split, WGAN_GP, device)
        elif method in _VARIANTS:
            model, training = _gan_detector(cfg, split, _VARIANTS[method], device)
        else:
            raise ValueError(f"Unknown method: {method}")
        proba_of = lambda X: predict_proba(model, X, device)

    train_seconds = time.perf_counter() - started
    proba_val = proba_of(split.X_val)
    # The decision rule is fitted on validation data only and is the same for every method.
    prior = np.bincount(split.y_train, minlength=split.n_classes) / len(split.y_train)
    decision = select_decision(split.y_val, proba_val, prior, cfg["decision"]["logit_lambdas"])
    result = {
        "val": detection_metrics(split.y_val, proba_val, decision, split.class_names),
        "training": training,
        "train_seconds": train_seconds,
        "class_names": split.class_names,
    }
    if evaluate_test:
        result["test"] = detection_metrics(split.y_test, proba_of(split.X_test), decision, split.class_names)
        if model is not None and cfg["project"]["save_checkpoints"]:
            path = get_path(cfg, "results") / "checkpoints" / "detection" / dataset / method / f"seed_{seed}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), path)
    return result
