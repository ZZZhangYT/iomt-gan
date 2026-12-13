"""E6: CICIoMT2024 without the capture-clock column.

E5 showed that on CICIoMT2024 the gain of the piecewise-linear encoding is carried by the single
column `iat`. In the published CICIoMT2024 tables that column is not an inter-arrival time but a
capture clock: each attack class occupies its own narrow band of values (for example, DDoS and
DoS training rows lie in disjoint intervals near 8.47e7), so a depth-8 tree on `iat` alone reaches
test F1 1.000 on DDoS and 0.999 on DoS. A feature that identifies the recording session rather
than the traffic cannot support claims about attack detection, so E6 repeats the E1 comparison and
the encoding ablation with that column removed and nothing else changed.

The settings stay frozen (they were tuned with the column present, which can only favour the
analysis that contains it). E6 was added after E5 had been seen and is reported as such.
"""
from __future__ import annotations

import copy

from .detection import run_detection
from .encoding import VARIANTS as E5_VARIANTS

CAPTURE_CLOCK = ["iat"]
DATASET = "ciciomt2024"
E6_METHODS = ["rf", "gbdt", "mlp", "mlp_smote", "mlp_wgangp", "proposed", "no_embedding", "mlp_noenc"]


def clockfree_config(cfg: dict, method: str) -> tuple[str, dict]:
    """The detector to train and its configuration: the frozen one minus the capture clock."""
    if method not in E6_METHODS:
        raise ValueError(f"Unknown E6 method: {method}")
    out = copy.deepcopy(cfg)
    out["data"][DATASET]["exclude_features"] = list(CAPTURE_CLOCK)
    # Checkpoints are keyed by detector and seed; saving here would overwrite the E1/E2 weights.
    out["project"]["save_checkpoints"] = False
    detector = method
    if method == "mlp_noenc":
        detector, overrides = E5_VARIANTS[method]
        for dotted, value in overrides.items():
            section, key = dotted.split(".")
            out[section][key] = value
    return detector, out


def run_clockfree(cfg: dict, dataset: str, method: str, seed: int) -> dict:
    if dataset != DATASET:
        raise ValueError("E6 is defined for CICIoMT2024 only")
    detector, variant_cfg = clockfree_config(cfg, method)
    result = run_detection(variant_cfg, dataset, detector, seed)
    result["variant"] = {"method": method, "detector": detector, "excluded_features": list(CAPTURE_CLOCK)}
    return result
