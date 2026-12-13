"""Data-leakage checks that must pass before any formal experiment."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

from ..config import get_path
from ..data.splits import _indices, _load_interim, get_split
from ..utils import atomic_write_json

MAX_ROWS = 50_000


def _macro(model, X_train, y_train, X_eval, y_eval) -> float:
    model.fit(X_train, y_train)
    return float(f1_score(y_eval, model.predict(X_eval), average="macro", zero_division=0))


def _sample(X, y, rng):
    if len(y) <= MAX_ROWS:
        return X, y
    pick = rng.choice(len(y), MAX_ROWS, replace=False)
    return X[pick], y[pick]


def _hashes(X: np.ndarray) -> np.ndarray:
    return pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy()


def run_leakage_checks(cfg: dict, dataset: str) -> dict:
    seed = cfg["project"]["dev_seed"]
    split = get_split(cfg, dataset, seed)
    rng = np.random.default_rng(seed)
    X_tr, y_tr = _sample(split.X_train, split.y_train, rng)
    X_te, y_te = _sample(split.X_test, split.y_test, rng)
    X_va, y_va = _sample(split.X_val, split.y_val, rng)
    report: dict = {"dataset": dataset, "seed": seed}

    # 1. Rows shared by training and evaluation data, compared before any transformation.
    data, _ = _load_interim(cfg, dataset)
    idx = _indices(cfg, dataset, seed, data)
    source, test_source = ("X", "X") if dataset == "wustl" else ("X_train", "X_test")
    train_hash = _hashes(data[source][idx["train"]])
    report["rows_in_val_also_in_train"] = int(np.isin(_hashes(data[source][idx["val"]]), train_hash).sum())
    report["rows_in_test_also_in_train"] = int(np.isin(_hashes(data[test_source][idx["test"]]), train_hash).sum())

    # 2. Shuffled training labels must give about chance performance.
    shuffled = rng.permutation(y_tr)
    forest = RandomForestClassifier(50, max_depth=12, n_jobs=-1, random_state=seed)
    shuffled_f1 = _macro(forest, X_tr, shuffled, X_te, y_te)
    chance = max(
        _macro(DummyClassifier(strategy=s, random_state=seed), X_tr, y_tr, X_te, y_te)
        for s in ("stratified", "prior")
    )
    report["shuffled_label_macro_f1"] = shuffled_f1
    report["chance_macro_f1"] = chance

    # 3. Identifiers should carry label information, which confirms why they are removed.
    if dataset == "wustl" and data["ids"].shape[1] > 0:
        forest = RandomForestClassifier(50, n_jobs=-1, random_state=seed)
        report["identifier_only_macro_f1"] = _macro(
            forest, data["ids"][idx["train"]], data["y"][idx["train"]], data["ids"][idx["test"]], data["y"][idx["test"]]
        )

    # 4. A single near-perfect feature is suspicious, for example a capture-time artefact.
    scores = {}
    for j, name in enumerate(split.feature_names):
        tree = DecisionTreeClassifier(max_depth=3, random_state=seed)
        scores[name] = _macro(tree, X_tr[:, [j]], y_tr, X_va[:, [j]], y_va)
    top = sorted(scores.items(), key=lambda kv: -kv[1])
    report["single_feature_top10"] = top[:10]
    report["single_feature_all"] = dict(top)
    report["single_feature_warnings"] = [name for name, s in top if s >= 0.99]

    # 5. The same check one class at a time. Check 4 averages over classes, so a column that
    # isolates only some classes, such as a capture clock on which each attack was recorded in its
    # own time window, scores far below its threshold. Added after E5 had pointed to such a column.
    names = split.class_names
    per_class = {}
    for j, name in enumerate(split.feature_names):
        for c, label in enumerate(names):
            tree = DecisionTreeClassifier(max_depth=3, random_state=seed)
            tree.fit(X_tr[:, [j]], y_tr == c)
            per_class[(name, label)] = float(f1_score(y_va == c, tree.predict(X_va[:, [j]]), zero_division=0))
    ranked = sorted(per_class.items(), key=lambda kv: -kv[1])
    report["single_feature_per_class_top10"] = [[f, c, s] for (f, c), s in ranked[:10]]
    report["single_feature_per_class_warnings"] = [[f, c, s] for (f, c), s in ranked if s >= 0.99]
    report["single_feature_per_class_all"] = [[f, c, s] for (f, c), s in ranked]
    report["single_feature_class_averaged"] = {f: scores[f] for f in sorted({f for f, _, _ in report["single_feature_per_class_warnings"]})}

    # 6. Does a flagged feature also separate the classes in the test data? A depth-8 tree on the
    # feature alone, trained on the training sample and scored per class on the test sample.
    flagged_test = {}
    for name in report["single_feature_class_averaged"]:
        j = split.feature_names.index(name)
        tree = DecisionTreeClassifier(max_depth=8, random_state=seed).fit(X_tr[:, [j]], y_tr)
        pred = tree.predict(X_te[:, [j]])
        per = f1_score(y_te, pred, average=None, labels=list(range(len(names))), zero_division=0)
        flagged_test[name] = {"macro_f1": float(per.mean()), "per_class_f1": dict(zip(names, map(float, per)))}
    report["flagged_feature_depth8_test"] = flagged_test

    overlap_ok = report["rows_in_val_also_in_train"] == 0 and report["rows_in_test_also_in_train"] == 0
    shuffle_ok = shuffled_f1 <= chance + 0.05
    report["checks"] = {"no_row_overlap": overlap_ok, "shuffled_labels_near_chance": shuffle_ok}
    report["passed"] = overlap_ok and shuffle_ok
    atomic_write_json(get_path(cfg, "results") / "leakage" / f"{dataset}.json", report)
    return report
