"""Seeding, logging, atomic files, and the result store."""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import platform
import random
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import EXPERIMENT_SECTIONS, get_path, section_hash


def get_logger(name: str = "iomt_gan") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(cfg: dict) -> torch.device:
    choice = cfg["project"].get("device", "auto")
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(choice)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_json_default)
    os.replace(tmp, path)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialise {type(value)}")


def git_info(root: str | Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": "not-a-git-repository", "dirty": None}


def interim_hash(cfg: dict, dataset: str) -> str:
    meta = get_path(cfg, "interim") / f"{dataset}.json"
    with open(meta, encoding="utf-8") as f:
        return json.load(f)["sha256"]


class ResultStore:
    """One JSON per run: results/raw/<experiment>/<dataset>/<method>/seed_<seed>.json."""

    def __init__(self, cfg: dict, experiment: str):
        self.cfg = cfg
        self.experiment = experiment
        self.root = get_path(cfg, "results")
        self.config_hash = section_hash(cfg, experiment)

    def path(self, dataset: str, method: str, seed: int) -> Path:
        return self.root / "raw" / self.experiment / dataset / method / f"seed_{seed}.json"

    def is_complete(self, dataset: str, method: str, seed: int) -> bool:
        path = self.path(dataset, method, seed)
        if not path.exists():
            return False
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)["metadata"]
        return (
            saved["config_hash"] == self.config_hash
            and saved["data_sha256"] == interim_hash(self.cfg, dataset)
        )

    def save(self, dataset: str, method: str, seed: int, result: dict) -> Path:
        sections = EXPERIMENT_SECTIONS[self.experiment]
        metadata = {
            "experiment": self.experiment,
            "dataset": dataset,
            "method": method,
            "seed": seed,
            "config_file": self.cfg["_config_file"],
            "config_hash": self.config_hash,
            "data_sha256": interim_hash(self.cfg, dataset),
            "hyperparameters": {name: self.cfg[name] for name in sections if name != "data"},
            "git": git_info(self.cfg["_root"]),
            "is_smoke": self.cfg["project"]["is_smoke"],
            "python": platform.python_version(),
            "torch": torch.__version__,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        }
        path = self.path(dataset, method, seed)
        atomic_write_json(path, {"metadata": metadata, "result": result})
        return path

    def log_failure(self, dataset: str, method: str, seed: int, error: Exception) -> None:
        path = self.root / "logs" / "failures.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if is_new:
                writer.writerow(["utc", "experiment", "dataset", "method", "seed", "error"])
            writer.writerow(
                [datetime.now(timezone.utc).isoformat(), self.experiment, dataset, method, seed, repr(error)]
            )
