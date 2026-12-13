"""Seeded splits and train-only preprocessing."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

import joblib
import numpy as np
from sklearn.model_selection import train_test_split

from ..config import get_path
from ..utils import atomic_write_json


class Preprocessor:
    """Signed log, constant-column removal, standardisation and clipping. Fitted on train only."""

    def __init__(self, signed_log: bool = True, clip: float = 10.0):
        self.signed_log = signed_log
        self.clip = clip

    def _log(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return np.sign(X) * np.log1p(np.abs(X)) if self.signed_log else X

    def fit(self, X: np.ndarray) -> "Preprocessor":
        Z = self._log(X)
        std = Z.std(axis=0)
        self.keep_ = std > 1e-12
        self.mean_ = Z[:, self.keep_].mean(axis=0)
        self.std_ = std[self.keep_]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = (self._log(X)[:, self.keep_] - self.mean_) / self.std_
        return np.clip(Z, -self.clip, self.clip).astype(np.float32)


@dataclass
class Split:
    dataset: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    class_names: list[str]
    feature_names: list[str]
    bio: Optional[dict] = None

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    @property
    def n_features(self) -> int:
        return self.X_train.shape[1]


def cap_per_class(y: np.ndarray, cap: int, rng: np.random.Generator) -> np.ndarray:
    """Return sorted positions keeping at most `cap` rows per class."""
    chosen = []
    for label in np.unique(y):
        positions = np.flatnonzero(y == label)
        chosen.append(rng.choice(positions, cap, replace=False) if len(positions) > cap else positions)
    return np.sort(np.concatenate(chosen))


def _load_interim(cfg: dict, dataset: str):
    folder = get_path(cfg, "interim")
    with open(folder / f"{dataset}.json", encoding="utf-8") as f:
        meta = json.load(f)
    return np.load(folder / f"{dataset}.npz"), meta


def _indices(cfg: dict, dataset: str, seed: int, data) -> dict[str, np.ndarray]:
    path = get_path(cfg, "processed") / dataset / f"seed_{seed}"
    file = path / "indices.npz"
    if file.exists():
        return dict(np.load(file))

    if dataset == "wustl":
        c = cfg["data"]["wustl"]
        y = data["y"]
        all_idx = np.arange(len(y))
        rest, test = train_test_split(all_idx, test_size=c["test_size"], stratify=y, random_state=seed)
        relative_val = c["val_size"] / (1.0 - c["test_size"])
        train, val = train_test_split(rest, test_size=relative_val, stratify=y[rest], random_state=seed)
    else:
        c = cfg["data"]["ciciomt2024"]
        y = data["y_train"]
        train, val = train_test_split(np.arange(len(y)), test_size=c["val_size"], stratify=y, random_state=seed)
        # The cap comes after the split, so validation keeps the natural class distribution.
        train = train[cap_per_class(y[train], c["max_train_per_class"], np.random.default_rng(seed))]
        test = np.arange(len(data["y_test"]))

    path.mkdir(parents=True, exist_ok=True)
    out = {"train": train, "val": val, "test": test}
    np.savez_compressed(file, **out)
    return out


def get_split(cfg: dict, dataset: str, seed: int) -> Split:
    data, meta = _load_interim(cfg, dataset)
    idx = _indices(cfg, dataset, seed, data)
    if dataset == "wustl":
        X = data["X"]
        X_tr, y_tr, X_va, y_va, X_te, y_te = X[idx["train"]], data["y"][idx["train"]], X[idx["val"]], data["y"][idx["val"]], X[idx["test"]], data["y"][idx["test"]]
    else:
        X, y = data["X_train"], data["y_train"]
        X_tr, y_tr, X_va, y_va = X[idx["train"]], y[idx["train"]], X[idx["val"]], y[idx["val"]]
        X_te, y_te = data["X_test"][idx["test"]], data["y_test"][idx["test"]]

    p = cfg["data"]["preprocessing"]
    prep = Preprocessor(p["signed_log"], p["clip"]).fit(X_tr)
    folder = get_path(cfg, "processed") / dataset / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(prep, folder / "preprocessor.joblib")
    names = [n for n, k in zip(meta["feature_names"], prep.keep_) if k]
    atomic_write_json(
        folder / "meta.json",
        {
            "seed": seed,
            "n_train": len(y_tr),
            "n_val": len(y_va),
            "n_test": len(y_te),
            "train_counts": np.bincount(y_tr, minlength=len(meta["class_names"])),
            "val_counts": np.bincount(y_va, minlength=len(meta["class_names"])),
            "test_counts": np.bincount(y_te, minlength=len(meta["class_names"])),
            "features_used": names,
            "data_sha256": meta["sha256"],
        },
    )

    bio = None
    if dataset == "wustl":
        bio = _bio_payload(data, idx, meta["biometric_names"])
    # Optional removal of named features (E6). The preprocessing is column-wise, so removing a
    # column after it is identical to never having it. The key is absent from the frozen config, so
    # every other experiment sees all features.
    excluded = cfg["data"][dataset].get("exclude_features", [])
    unknown = sorted(set(excluded) - set(names))
    if unknown:
        raise ValueError(f"Cannot exclude unknown features: {unknown}")
    cols = [i for i, n in enumerate(names) if n not in set(excluded)]
    return Split(
        dataset,
        prep.transform(X_tr)[:, cols],
        y_tr,
        prep.transform(X_va)[:, cols],
        y_va,
        prep.transform(X_te)[:, cols],
        y_te,
        meta["class_names"],
        [names[i] for i in cols],
        bio,
    )


def _bio_payload(data, idx: dict, names: list[str]) -> dict:
    """Normal-traffic biometrics, standardised with statistics from the training part only."""
    out = {"names": names}
    normal = {part: idx[part][data["y"][idx[part]] == 0] for part in ("train", "val", "test")}
    train = data["X_bio"][normal["train"]]
    mean, std = train.mean(axis=0), train.std(axis=0)
    std = np.where(std < 1e-9, 1.0, std)
    out["mean"], out["std"] = mean, std
    for part, positions in normal.items():
        out[part] = ((data["X_bio"][positions] - mean) / std).astype(np.float32)
    return out
