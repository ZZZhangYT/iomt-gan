"""E5: what the piecewise-linear encoding contributes, and where.

The ablation of E2 removes the encoding from the proposed detector on one dataset. E5 asks three
narrower questions with the cheapest detector that receives the encoding, the plain MLP:

1. Generality. Does removing the encoding hurt a detector that has no adversarial training, on
   both datasets? (`mlp_noenc`; `no_embedding` adds the proposed detector on WUSTL-EHMS-2020,
   which E2 does not cover.)
2. Dose-response. How does accuracy change with the number of quantile bins? (`mlp_bins<k>`;
   the 32-bin point is the E1 MLP, which uses the frozen configuration.)
3. Localization. Is the gain carried by the inter-arrival-time feature that separates DDoS from
   DoS? (`mlp_iat_only` encodes that feature alone; `mlp_no_iat` encodes every feature but it.)

Every variant is the frozen configuration with one named change, so the analysis cannot select
settings; it is a post hoc sensitivity analysis and is reported as such.
"""
from __future__ import annotations

from ..config import set_dotted
from .detection import run_detection

TIMING_FEATURE = "iat"

# method -> (detector actually trained, dotted overrides of the frozen config)
VARIANTS: dict[str, tuple[str, dict]] = {
    "mlp_noenc": ("mlp", {"classifier.embedding": "none"}),
    "no_embedding": ("no_embedding", {}),
    "mlp_bins4": ("mlp", {"classifier.embedding_bins": 4}),
    "mlp_bins8": ("mlp", {"classifier.embedding_bins": 8}),
    "mlp_bins16": ("mlp", {"classifier.embedding_bins": 16}),
    "mlp_bins64": ("mlp", {"classifier.embedding_bins": 64}),
    "mlp_iat_only": ("mlp", {"classifier.embedding_only": [TIMING_FEATURE]}),
    "mlp_no_iat": ("mlp", {"classifier.embedding_exclude": [TIMING_FEATURE]}),
}
E5_PLAN = {
    "ciciomt2024": ["mlp_noenc", "mlp_bins4", "mlp_bins8", "mlp_bins16", "mlp_bins64", "mlp_iat_only", "mlp_no_iat"],
    "wustl": ["mlp_noenc", "no_embedding"],
}
BIN_SWEEP = {"mlp_noenc": 0, "mlp_bins4": 4, "mlp_bins8": 8, "mlp_bins16": 16, "mlp": 32, "mlp_bins64": 64}


def variant_config(cfg: dict, method: str) -> tuple[str, dict]:
    """The detector to train and the configuration it is trained with."""
    if method not in VARIANTS:
        raise ValueError(f"Unknown E5 method: {method}")
    detector, overrides = VARIANTS[method]
    # Checkpoints are keyed by the detector name, so saving them here would overwrite the E1 and
    # E2 weights of the same detector and seed.
    out = set_dotted(cfg, "project.save_checkpoints", False)
    for dotted, value in overrides.items():
        if dotted.endswith(("embedding_only", "embedding_exclude")):
            # Restriction keys are absent from the frozen config by design, so set_dotted would
            # reject them; `out` is already a private copy, so they are added directly.
            out["classifier"][dotted.split(".")[-1]] = value
        else:
            out = set_dotted(out, dotted, value)
    return detector, out


def run_encoding_analysis(cfg: dict, dataset: str, method: str, seed: int) -> dict:
    detector, variant_cfg = variant_config(cfg, method)
    result = run_detection(variant_cfg, dataset, detector, seed)
    result["variant"] = {"method": method, "detector": detector, "overrides": VARIANTS[method][1]}
    return result
