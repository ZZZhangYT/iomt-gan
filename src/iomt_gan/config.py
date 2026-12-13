"""Configuration loading and the hashes that tie each result to its settings."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

# Settings that can change each experiment's results.
EXPERIMENT_SECTIONS = {
    "e1": ["data", "augment", "rf", "gbdt", "classifier", "gan", "decision"],
    "e2": ["data", "augment", "classifier", "gan", "decision"],
    "e3": ["data", "transmission"],
    "e4": ["data", "classifier", "gan", "transmission", "overhead", "rf", "gbdt"],
    "e5": ["data", "augment", "classifier", "gan", "decision"],
    "e6": ["data", "augment", "rf", "gbdt", "classifier", "gan", "decision"],
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve()
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    parent = cfg.pop("inherit", None)
    if parent:
        cfg = _merge(load_config(path.parent / parent), cfg)
    cfg["_root"] = str(path.parent.parent)
    cfg["_config_file"] = path.name
    return cfg


def get_path(cfg: dict, key: str) -> Path:
    return Path(cfg["_root"]) / cfg["paths"][key]


def set_dotted(cfg: dict, dotted: str, value: Any) -> dict:
    """Return a copy of cfg with one nested value replaced, e.g. gan.lambda_cls."""
    out = copy.deepcopy(cfg)
    node = out
    *parents, leaf = dotted.split(".")
    for name in parents:
        node = node[name]
    if leaf not in node:
        raise KeyError(f"Unknown setting: {dotted}")
    node[leaf] = value
    return out


def section_hash(cfg: dict, experiment: str) -> str:
    selected = {name: cfg[name] for name in EXPERIMENT_SECTIONS[experiment]}
    text = json.dumps(selected, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:12]
