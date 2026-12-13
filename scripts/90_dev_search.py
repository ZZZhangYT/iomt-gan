"""Validation-only search on the development seed.

Every candidate is scored on the validation split of `project.dev_seed`; the test split is never
read. Results are appended to results/tuning/dev_search.csv so several invocations accumulate.

Example:
    python scripts/90_dev_search.py --dataset ciciomt2024 --method mlp \
        --set "baseline:" "deeper:classifier.max_epochs=200,classifier.norm=layer"
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from iomt_gan.config import load_config, set_dotted
from iomt_gan.experiments.detection import run_detection
from iomt_gan.utils import get_logger

log = get_logger()

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--config", default="configs/default.yaml")
parser.add_argument("--dataset", required=True)
parser.add_argument("--method", default="proposed")
parser.add_argument("--set", nargs="+", required=True, help='"label:dotted=value,dotted=value" ("label:" means unchanged)')
parser.add_argument("--out", default="results/tuning/dev_search.csv")
args = parser.parse_args()


def parse_value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def split_top_level(body: str) -> list[str]:
    """Split on commas outside brackets, so a list value such as [512,256] stays intact."""
    parts, depth, current = [], 0, []
    for ch in body:
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return [p.strip() for p in parts if p.strip()]


def apply(cfg: dict, spec: str) -> tuple[str, dict, dict]:
    label, _, body = spec.partition(":")
    changes = {}
    for item in split_top_level(body):
        name, _, value = item.partition("=")
        changes[name.strip()] = parse_value(value.strip())
    out = cfg
    for name, value in changes.items():
        out = set_dotted(out, name, value)
    return label, out, changes


base = load_config(args.config)
seed = base["project"]["dev_seed"]
rows = []
for spec in args.set:
    label, cfg, changes = apply(base, spec)
    started = time.perf_counter()
    result = run_detection(cfg, args.dataset, args.method, seed, evaluate_test=False)
    val, training = result["val"], result["training"]
    row = {
        "dataset": args.dataset,
        "method": args.method,
        "label": label,
        "changes": json.dumps(changes, sort_keys=True),
        "val_macro_f1": round(val["macro_f1"], 4),
        "val_pr_auc": round(val["macro_pr_auc"], 4),
        "val_accuracy": round(val["accuracy"], 4),
        "val_far": round(val["false_alarm_rate"], 4),
        "epochs_run": training.get("epochs_run"),
        "best_epoch": training.get("best_epoch"),
        "synthetic_rows": training.get("synthetic_rows"),
        "seconds": round(time.perf_counter() - started, 1),
        **{f"recall_{name}": round(value, 4) for name, value in val["per_class_recall"].items()},
    }
    rows.append(row)
    log.info("%s", {k: v for k, v in row.items() if k != "changes"})

table = pd.DataFrame(rows)
path = Path(base["_root"]) / args.out
path.parent.mkdir(parents=True, exist_ok=True)
# Datasets have different class names, so appending raw frames would produce rows of unequal
# width and an unparseable file. Earlier rows are read back and the union of columns is kept.
if path.exists():
    previous = pd.read_csv(path)
    table = pd.concat([previous, table], ignore_index=True)
table.to_csv(path, index=False)
print(table.tail(len(rows)).drop(columns=["changes"]).to_string(index=False))
