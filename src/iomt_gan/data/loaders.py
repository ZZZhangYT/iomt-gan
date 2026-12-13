"""Convert the downloaded CSV files into one versioned interim file per dataset."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import get_path
from ..utils import atomic_write_json, get_logger, sha256_file

log = get_logger()
CIC_CLASSES = ["Benign", "DDoS", "DoS", "MQTT", "Recon", "Spoofing"]


def cic_label_from_filename(name: str) -> str:
    """Map a CICIoMT2024 attack file name to one of the six study classes."""
    n = name.lower()
    if n.startswith("benign"):
        return "Benign"
    if n.startswith("mqtt"):      # includes MQTT-DDoS and MQTT-DoS, as in the dataset's five attack groups
        return "MQTT"
    if n.startswith("recon"):
        return "Recon"
    if "spoofing" in n:
        return "Spoofing"
    if "ddos" in n:
        return "DDoS"
    if "dos" in n:
        return "DoS"
    raise ValueError(f"Cannot map file to a class: {name}. Update cic_label_from_filename.")


def _unique_mask(hashes: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Keep one row per feature vector and remove vectors that carry conflicting labels."""
    frame = pd.DataFrame({"h": hashes, "y": y})
    conflict = (frame.groupby("h")["y"].transform("nunique") > 1).to_numpy()
    first = ~frame.duplicated("h").to_numpy()
    keep = first & ~conflict
    return keep, int((~first & ~conflict).sum()), int(conflict.sum())


def _save(cfg: dict, dataset: str, arrays: dict, meta: dict) -> None:
    folder = get_path(cfg, "interim")
    folder.mkdir(parents=True, exist_ok=True)
    npz = folder / f"{dataset}.npz"
    np.savez(npz, **arrays)                       # uncompressed, so loading stays fast
    meta["sha256"] = sha256_file(npz)
    atomic_write_json(folder / f"{dataset}.json", meta)
    log.info("Saved %s (sha256 %s)", npz, meta["sha256"][:12])


def _resolve(df: pd.DataFrame, names: list[str], required: bool) -> list[str]:
    lookup = {c.lower(): c for c in df.columns}
    found, missing = [], []
    for name in names:
        (found.append(lookup[name.lower()]) if name.lower() in lookup else missing.append(name))
    if missing and required:
        raise KeyError(f"Missing columns {missing}. File has: {list(df.columns)}")
    if missing:
        log.warning("Columns not found and skipped: %s", missing)
    return found


def build_wustl(cfg: dict) -> None:
    c = cfg["data"]["wustl"]
    df = pd.read_csv(get_path(cfg, "raw") / c["csv"])
    df.columns = [col.strip() for col in df.columns]
    rows_raw = len(df)

    label = _resolve(df, [c["label_column"]], required=True)[0]
    identifiers = _resolve(df, c["identifier_columns"], required=False)
    biometrics = _resolve(df, c["biometric_columns"], required=True)
    dropped = _resolve(df, c["drop_columns"], required=False)

    excluded = {label, *identifiers, *dropped, *biometrics}
    features = [col for col in df.columns if col not in excluded]
    numeric = df[features + biometrics].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    keep = numeric.notna().all(axis=1)
    rows_invalid = int((~keep).sum())
    df, numeric = df.loc[keep].reset_index(drop=True), numeric.loc[keep].reset_index(drop=True)

    # Duplicates are judged on the detection features only, otherwise copies could cross the split.
    detection_columns = features + biometrics if c["use_biometrics_for_detection"] else features
    hashes = pd.util.hash_pandas_object(numeric[detection_columns], index=False).to_numpy()
    unique, rows_duplicate, conflicts = _unique_mask(hashes, df[label].astype(int).to_numpy())
    df, numeric = df.loc[unique].reset_index(drop=True), numeric.loc[unique].reset_index(drop=True)

    ids = np.column_stack([pd.factorize(df[col].astype(str))[0] for col in identifiers]) if identifiers else np.empty((len(df), 0))
    X_all = numeric[features].to_numpy(np.float32)
    X_bio = numeric[biometrics].to_numpy(np.float32)
    y = df[label].astype(np.int64).to_numpy()
    if c["use_biometrics_for_detection"]:
        X_all, features = np.hstack([X_all, X_bio]), features + biometrics

    _save(
        cfg,
        "wustl",
        {"X": X_all, "X_bio": X_bio, "y": y, "ids": ids.astype(np.int32)},
        {
            "dataset": "wustl",
            "class_names": ["Normal", "Attack"],
            "feature_names": features,
            "biometric_names": biometrics,
            "identifier_names": identifiers,
            "rows_raw": rows_raw,
            "rows_invalid": rows_invalid,
            "rows_duplicate_removed": rows_duplicate,
            "rows_conflicting_labels": conflicts,
            "rows_final": len(df),
        },
    )


def _cic_files(root: Path, part: str) -> list[Path]:
    files = []
    for path in root.rglob("*.csv"):
        parts = [p.lower() for p in path.relative_to(root).parts[:-1]]
        if "attacks" in parts and "bluetooth" not in parts and part in parts:
            files.append(path)
    if not files:
        raise FileNotFoundError(f"No {part} CSV files under {root}. See data/README.md for the expected layout.")
    return sorted(files)


def _read_cic(files: list[Path], drop: list[str], columns: list[str] | None):
    frames, labels, counts = [], [], {"invalid": 0}
    for path in files:
        frame = pd.read_csv(path)
        frame.columns = [col.strip() for col in frame.columns]
        frame = frame.drop(columns=[col for col in drop if col in frame.columns])
        if columns is None:
            columns = list(frame.columns)
        if set(frame.columns) != set(columns):
            raise ValueError(f"{path.name}: columns differ from the first file")
        values = frame[columns].apply(pd.to_numeric, errors="coerce").astype(np.float32)
        values = values.replace([np.inf, -np.inf], np.nan)
        keep = values.notna().all(axis=1)
        counts["invalid"] += int((~keep).sum())
        values = values.loc[keep]
        frames.append(values)
        labels.append(np.full(len(values), CIC_CLASSES.index(cic_label_from_filename(path.name)), dtype=np.int64))
        log.info("%s: %d rows", path.name, len(values))
    return pd.concat(frames, ignore_index=True), np.concatenate(labels), columns, counts


def build_ciciomt(cfg: dict) -> None:
    c = cfg["data"]["ciciomt2024"]
    root = get_path(cfg, "raw") / c["root"]
    train, y_train, columns, n_train = _read_cic(_cic_files(root, "train"), c["drop_columns"], None)
    test, y_test, _, n_test = _read_cic(_cic_files(root, "test"), c["drop_columns"], columns)

    stats = {"train_raw": len(train), "test_raw": len(test), "train_invalid": n_train["invalid"], "test_invalid": n_test["invalid"]}
    if c["dedupe"]:
        h_train = pd.util.hash_pandas_object(train, index=False).to_numpy()
        h_test = pd.util.hash_pandas_object(test, index=False).to_numpy()
        keep_train, train_duplicates, train_conflicts = _unique_mask(h_train, y_train)
        train, y_train, h_train = train.loc[keep_train], y_train[keep_train], h_train[keep_train]
        unique_test, test_duplicates, test_conflicts = _unique_mask(h_test, y_test)
        not_in_train = ~np.isin(h_test, h_train)
        keep_test = unique_test & not_in_train
        stats |= {
            "train_duplicates_removed": train_duplicates,
            "train_conflicting_labels_removed": train_conflicts,
            "test_duplicates_removed": test_duplicates,
            "test_conflicting_labels_removed": test_conflicts,
            "test_rows_also_in_train_removed": int((unique_test & ~not_in_train).sum()),
        }
        test, y_test = test.loc[keep_test], y_test[keep_test]

    _save(
        cfg,
        "ciciomt2024",
        {"X_train": train.to_numpy(np.float32), "y_train": y_train, "X_test": test.to_numpy(np.float32), "y_test": y_test},
        {"dataset": "ciciomt2024", "class_names": CIC_CLASSES, "feature_names": columns, **stats},
    )


BUILDERS = {"wustl": build_wustl, "ciciomt2024": build_ciciomt}
