"""Small grid search. It reads validation results only and never touches test metrics."""
from __future__ import annotations

import itertools

import pandas as pd

from ..config import get_path, set_dotted
from ..utils import get_device, get_logger, set_seed
from .detection import run_detection
from ..data.splits import get_split
from ..training.transmission import train_payload_codec

log = get_logger()


def _combinations(grid: dict):
    names = list(grid)
    for values in itertools.product(*grid.values()):
        yield dict(zip(names, values))


def _with(cfg: dict, setting: dict) -> dict:
    out = cfg
    for name, value in setting.items():
        out = set_dotted(out, name, value)
    return out


def tune(cfg: dict, datasets: list[str]) -> pd.DataFrame:
    seed = cfg["project"]["dev_seed"]
    rows = []
    for dataset in datasets:
        for setting in _combinations(cfg["tuning"]["detection"]):
            result = run_detection(_with(cfg, setting), dataset, "proposed", seed, evaluate_test=False)
            rows.append({"task": "detection", "dataset": dataset, **setting, "val_macro_f1": result["val"]["macro_f1"]})
            log.info("%s", rows[-1])

    bio = get_split(cfg, "wustl", seed).bio
    for setting in _combinations(cfg["tuning"]["transmission"]):
        candidate = _with(cfg, setting)
        set_seed(seed)
        _, _, info = train_payload_codec(bio["train"], bio["val"], candidate["transmission"], get_device(cfg), keyed=True)
        last = info["history"][-1]
        rows.append({"task": "transmission", "dataset": "wustl", **setting, "val_score": info["best_val_score"], "val_rec_mse": last["val_rec_mse"], "val_eve_mse": last["val_eve_mse"]})
        log.info("%s", rows[-1])

    table = pd.DataFrame(rows)
    path = get_path(cfg, "results") / "tuning" / "validation_grid.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table
