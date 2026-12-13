"""Build the manuscript tables from the saved run files."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import get_path, section_hash
from ..utils import get_logger
from .stats import format_p, holm, mean_sd, paired_t, paired_tests, value_range

log = get_logger()
METHOD_LABELS = {
    "rf": "RF",
    "gbdt": "GBDT",
    "mlp": "MLP",
    "mlp_smote": "MLP + SMOTE",
    "mlp_wgangp": "MLP + WGAN-GP",
    "proposed": "GAN detector",
    # Named as in the manuscript, so generated figures and tables use one vocabulary:
    # module A is minority-aware training and module B is stabilized adversarial learning.
    "no_module_a": "Without MAT",
    "no_module_b": "Without SAL",
    "no_embedding": "Without numeric encoding",
    "mlp_noenc": "MLP without encoding",
    "mlp_bins4": "MLP, 4 bins",
    "mlp_bins8": "MLP, 8 bins",
    "mlp_bins16": "MLP, 16 bins",
    "mlp_bins64": "MLP, 64 bins",
    "mlp_iat_only": "MLP, inter-arrival time encoded only",
    "mlp_no_iat": "MLP, all but inter-arrival time encoded",
    "autoencoder": "Autoencoder control",
}
DATASET_LABELS = {"wustl": "WUSTL-EHMS-2020", "ciciomt2024": "CICIoMT2024"}
# E3 reuses the method key "proposed" for the keyed codec.
TX_LABELS = {"proposed": "Keyed codec", "autoencoder": "Unkeyed control"}
COMPONENT_LABELS = {"Proposed detector": "GAN detector", "RF detector": "Random Forest detector"}


def load_runs(cfg: dict, experiment: str) -> dict:
    """Return runs[dataset][method][seed]. Results from older settings are refused."""
    root = get_path(cfg, "results") / "raw" / experiment
    runs: dict = defaultdict(lambda: defaultdict(dict))
    expected = section_hash(cfg, experiment)
    stale = []
    for path in sorted(root.glob("*/*/seed_*.json")):
        with open(path, encoding="utf-8") as f:
            record = json.load(f)
        meta = record["metadata"]
        if meta["config_hash"] != expected:
            stale.append(str(path))
            continue
        runs[meta["dataset"]][meta["method"]][meta["seed"]] = record["result"]
    if stale:
        raise RuntimeError(f"{len(stale)} run files use other settings. Re-run them or delete them. First: {stale[0]}")
    return runs


def _aligned(runs: dict, dataset: str, methods: list[str], seeds: list[int]) -> tuple[list[str], list[int]]:
    usable = [m for m in methods if m in runs[dataset]]
    common = [s for s in seeds if all(s in runs[dataset][m] for m in usable)]
    if len(common) < len(seeds) or len(usable) < len(methods):
        log.warning("%s: incomplete runs, using methods %s and seeds %s", dataset, usable, common)
    return usable, common


def _values(runs, dataset, method, seeds, key):
    return np.array([runs[dataset][method][s]["test"][key] for s in seeds], float)


def table_detection(cfg: dict, e1: dict) -> pd.DataFrame:
    from ..experiments.detection import E1_METHODS

    seeds, rows = cfg["project"]["seeds"], []
    for dataset in e1:
        methods, common = _aligned(e1, dataset, E1_METHODS, seeds)
        others = [m for m in methods if m != "proposed"]
        ours = _values(e1, dataset, "proposed", common, "macro_f1") if "proposed" in methods else None
        tests = {m: paired_tests(ours, _values(e1, dataset, m, common, "macro_f1")) for m in others} if ours is not None else {}
        rows.extend(_test_rows(e1, dataset, methods, common, tests, "Method", detection=True))
    return pd.DataFrame(rows)


def _test_rows(runs, dataset, methods, common, tests, label, detection=False,
               diff_label: str = "Difference (GAN detector - row)") -> list[dict]:
    """One row per method with descriptive statistics and Holm-corrected paired tests.

    Both the t-test and the exact permutation test are corrected within the family, and the
    Shapiro-Wilk p value of the paired differences is reported to justify the t-test.
    """
    others = [m for m in methods if m in tests]
    holm_t = dict(zip(others, holm([tests[m]["p"] for m in others]))) if others else {}
    holm_perm = dict(zip(others, holm([tests[m]["p_perm"] for m in others]))) if others else {}
    rows = []
    for m in methods:
        t = tests.get(m)
        f1 = _values(runs, dataset, m, common, "macro_f1")
        row = {"Dataset": DATASET_LABELS[dataset], label: METHOD_LABELS[m], "n": len(common),
               "Macro-F1": mean_sd(f1), "Macro-F1 range": value_range(f1),
               "PR-AUC": mean_sd(_values(runs, dataset, m, common, "macro_pr_auc"))}
        if detection:
            row["False alarm rate"] = mean_sd(_values(runs, dataset, m, common, "false_alarm_rate"))
            row["Accuracy"] = mean_sd(_values(runs, dataset, m, common, "accuracy"))
        row.update(
            {
                diff_label: f"{t['mean_diff']:.4f}" if t else "-",
                "95% CI": f"[{t['ci95_low']:.4f}, {t['ci95_high']:.4f}]" if t else "-",
                "t (df)": f"{t['t']:.3f} ({t['df']})" if t else "-",
                "Raw p": format_p(t["p"]) if t else "-",
                "Holm p": format_p(holm_t[m]) if t else "-",
                "Permutation Holm p": format_p(holm_perm[m]) if t else "-",
                "Shapiro p": format_p(t["shapiro_p"]) if t else "-",
            }
        )
        rows.append(row)
    return rows


def table_false_alarm_tests(cfg: dict, e1: dict) -> pd.DataFrame:
    """Secondary test family: false alarm rate of the proposed method against each baseline.

    Holm correction is applied within each dataset, separately from the Macro-F1 family of
    Table 4, because this is a declared secondary comparison rather than the primary metric.
    """
    from ..experiments.detection import E1_METHODS

    seeds, rows = cfg["project"]["seeds"], []
    for dataset in e1:
        methods, common = _aligned(e1, dataset, E1_METHODS, seeds)
        if "proposed" not in methods or not common:
            continue
        ours = _values(e1, dataset, "proposed", common, "false_alarm_rate")
        others = [m for m in methods if m != "proposed"]
        tests = {m: paired_tests(ours, _values(e1, dataset, m, common, "false_alarm_rate")) for m in others}
        adjusted = dict(zip(others, holm([tests[m]["p"] for m in others])))
        adjusted_perm = dict(zip(others, holm([tests[m]["p_perm"] for m in others])))
        for m in others:
            t = tests[m]
            rows.append(
                {
                    "Dataset": DATASET_LABELS[dataset],
                    "Comparison": f"GAN detector - {METHOD_LABELS[m]}",
                    "n": len(common),
                    "Mean difference": f"{t['mean_diff']:.4f}",
                    "95% CI": f"[{t['ci95_low']:.4f}, {t['ci95_high']:.4f}]",
                    "t (df)": f"{t['t']:.3f} ({t['df']})",
                    "Raw p": format_p(t["p"]),
                    "Holm p": format_p(adjusted[m]),
                    "Permutation Holm p": format_p(adjusted_perm[m]),
                    "Shapiro p": format_p(t["shapiro_p"]),
                }
            )
    return pd.DataFrame(rows)


def table_per_class(cfg: dict, e1: dict, e2: dict | None = None) -> pd.DataFrame:
    """Per-class recall of every E1 method, followed by the E2 ablation variants."""
    from ..experiments.detection import E1_METHODS, E2_METHODS

    seeds, rows = cfg["project"]["seeds"], []
    sources = [(e1, E1_METHODS)] + ([(e2, E2_METHODS)] if e2 else [])
    for runs, wanted in sources:
        for dataset in runs:
            methods, common = _aligned(runs, dataset, wanted, seeds)
            if not common:
                continue
            for m in methods:
                names = runs[dataset][m][common[0]]["class_names"]
                row = {"Dataset": DATASET_LABELS[dataset], "Method": METHOD_LABELS[m]}
                for c in names:
                    row[f"Recall {c}"] = mean_sd([runs[dataset][m][s]["test"]["per_class_recall"][c] for s in common])
                rows.append(row)
    return pd.DataFrame(rows)


def table_ablation(cfg: dict, e1: dict, e2: dict, dataset: str = "ciciomt2024") -> pd.DataFrame:
    seeds = cfg["project"]["seeds"]
    if dataset not in e1 or dataset not in e2 or "proposed" not in e1[dataset]:
        return pd.DataFrame()
    from ..experiments.detection import E2_METHODS

    merged = {dataset: {**e2[dataset], "proposed": e1[dataset]["proposed"]}}
    methods = ["proposed", *E2_METHODS]
    methods, common = _aligned(merged, dataset, methods, seeds)
    ours = _values(merged, dataset, "proposed", common, "macro_f1")
    others = [m for m in methods if m != "proposed"]
    tests = {m: paired_tests(ours, _values(merged, dataset, m, common, "macro_f1")) for m in others}
    return pd.DataFrame(_test_rows(merged, dataset, methods, common, tests, "Variant"))


def table_encoding(cfg: dict, e1: dict, e5: dict) -> pd.DataFrame:
    """E5: each encoding variant of the MLP against the frozen MLP of E1, on the same seeds.

    The family is corrected within each dataset. The 32-bin point of the dose-response is the E1
    MLP itself, so it appears as the reference row.
    """
    from ..experiments.encoding import E5_PLAN

    seeds, rows = cfg["project"]["seeds"], []
    for dataset, wanted in E5_PLAN.items():
        if dataset not in e5 or dataset not in e1:
            continue
        merged = {dataset: {**e5[dataset], "mlp": e1[dataset].get("mlp", {}), "proposed_ref": e1[dataset].get("proposed", {})}}
        mlp_variants = [m for m in wanted if m != "no_embedding"]
        methods, common = _aligned(merged, dataset, ["mlp", *mlp_variants], seeds)
        if "mlp" in methods and common:
            ref = _values(merged, dataset, "mlp", common, "macro_f1")
            tests = {m: paired_tests(ref, _values(merged, dataset, m, common, "macro_f1")) for m in methods if m != "mlp"}
            for row in _test_rows(merged, dataset, methods, common, tests, "Variant", diff_label="Difference (reference - row)"):
                row["Reference"] = "MLP (32 bins)"
                rows.append(row)
        if "no_embedding" in wanted and "no_embedding" in merged[dataset] and merged[dataset]["proposed_ref"]:
            pair = {dataset: {"proposed": merged[dataset]["proposed_ref"], "no_embedding": merged[dataset]["no_embedding"]}}
            methods, common = _aligned(pair, dataset, ["proposed", "no_embedding"], seeds)
            ref = _values(pair, dataset, "proposed", common, "macro_f1")
            tests = {"no_embedding": paired_tests(ref, _values(pair, dataset, "no_embedding", common, "macro_f1"))}
            for row in _test_rows(pair, dataset, methods, common, tests, "Variant", diff_label="Difference (reference - row)"):
                row["Reference"] = "GAN detector"
                rows.append(row)
    return pd.DataFrame(rows)


def table_clock_effect(cfg: dict, e1: dict, e6: dict, dataset: str = "ciciomt2024") -> pd.DataFrame:
    """E1 (all features) against E6 (capture clock removed) for every method, paired by seed.

    The two analyses share seeds, splits and settings, so each difference isolates the column.
    Holm correction is applied across the methods.
    """
    from ..experiments.clockfree import E6_METHODS

    seeds = cfg["project"]["seeds"]
    with_clock = {**e1.get(dataset, {}), **_e5_e2_noenc(cfg, dataset)}
    methods = [m for m in E6_METHODS if m in e6.get(dataset, {}) and m in with_clock]
    rows, tests, f1 = [], {}, {}
    for m in methods:
        common = [s for s in seeds if s in with_clock[m] and s in e6[dataset][m]]
        a = np.array([with_clock[m][s]["test"]["macro_f1"] for s in common], float)
        b = np.array([e6[dataset][m][s]["test"]["macro_f1"] for s in common], float)
        tests[m], f1[m] = paired_tests(a, b), (a, b, len(common))
    adjusted = dict(zip(methods, holm([tests[m]["p"] for m in methods]))) if methods else {}
    adjusted_perm = dict(zip(methods, holm([tests[m]["p_perm"] for m in methods]))) if methods else {}
    for m in methods:
        a, b, n = f1[m]
        t = tests[m]
        rows.append(
            {
                "Method": METHOD_LABELS[m],
                "n": n,
                "Macro-F1 with clock": mean_sd(a),
                "Macro-F1 without clock": mean_sd(b),
                "Difference (with - without)": f"{t['mean_diff']:.4f}",
                "95% CI": f"[{t['ci95_low']:.4f}, {t['ci95_high']:.4f}]",
                "t (df)": f"{t['t']:.3f} ({t['df']})",
                "Holm p": format_p(adjusted[m]),
                "Permutation Holm p": format_p(adjusted_perm[m]),
                "Shapiro p": format_p(t["shapiro_p"]),
            }
        )
    return pd.DataFrame(rows)


def _e5_e2_noenc(cfg: dict, dataset: str) -> dict:
    """With-clock runs of the two encoding-free detectors: E2 `no_embedding` and E5 `mlp_noenc`."""
    out = {}
    e2, e5 = load_runs(cfg, "e2"), load_runs(cfg, "e5")
    if "no_embedding" in e2.get(dataset, {}):
        out["no_embedding"] = e2[dataset]["no_embedding"]
    if "mlp_noenc" in e5.get(dataset, {}):
        out["mlp_noenc"] = e5[dataset]["mlp_noenc"]
    return out


def table_clockfree_encoding(cfg: dict, e6: dict, dataset: str = "ciciomt2024") -> pd.DataFrame:
    """Encoding ablation without the capture clock: MLP and proposed, each with and without encoding."""
    seeds, rows = cfg["project"]["seeds"], []
    runs = e6.get(dataset, {})
    pairs = [("mlp", "mlp_noenc", "MLP"), ("proposed", "no_embedding", "GAN detector")]
    tests, kept = {}, []
    for ref, alt, name in pairs:
        if ref in runs and alt in runs:
            common = [s for s in seeds if s in runs[ref] and s in runs[alt]]
            a = _values({dataset: runs}, dataset, ref, common, "macro_f1")
            b = _values({dataset: runs}, dataset, alt, common, "macro_f1")
            tests[name], kept = paired_tests(a, b), kept + [(ref, alt, name, common, a, b)]
    adjusted = dict(zip(tests, holm([t["p"] for t in tests.values()]))) if tests else {}
    adjusted_perm = dict(zip(tests, holm([t["p_perm"] for t in tests.values()]))) if tests else {}
    for ref, alt, name, common, a, b in kept:
        t = tests[name]
        rows.append(
            {
                "Detector": name,
                "n": len(common),
                "Macro-F1 with encoding": mean_sd(a),
                "Macro-F1 without encoding": mean_sd(b),
                "Difference (with - without)": f"{t['mean_diff']:.4f}",
                "95% CI": f"[{t['ci95_low']:.4f}, {t['ci95_high']:.4f}]",
                "t (df)": f"{t['t']:.3f} ({t['df']})",
                "Holm p": format_p(adjusted[name]),
                "Permutation Holm p": format_p(adjusted_perm[name]),
                "Shapiro p": format_p(t["shapiro_p"]),
            }
        )
    return pd.DataFrame(rows)


def _macro_f1_from_confusion(matrix: np.ndarray) -> float:
    tp = np.diag(matrix).astype(float)
    precision = tp / np.maximum(matrix.sum(axis=0), 1)
    recall = tp / np.maximum(matrix.sum(axis=1), 1)
    f1 = np.where(precision + recall > 0, 2 * precision * recall / np.maximum(precision + recall, 1e-12), 0.0)
    return float(f1.mean())


def table_merged_flood(cfg: dict, e1: dict, e6: dict, dataset: str = "ciciomt2024") -> pd.DataFrame:
    """Descriptive: Macro-F1 when DDoS and DoS are merged after prediction (five classes).

    Computed from the saved test confusion matrices, so no model is re-run.
    """
    from ..experiments.detection import E1_METHODS

    seeds, rows = cfg["project"]["seeds"], []
    for features, runs in (("All published", e1.get(dataset, {})), ("Without iat", e6.get(dataset, {}))):
        for m in [m for m in E1_METHODS if m in runs]:
            common = [s for s in seeds if s in runs[m]]
            names = runs[m][common[0]]["class_names"]
            groups = [[i] for i, c in enumerate(names) if c not in ("DDoS", "DoS")]
            groups.insert(1, [names.index("DDoS"), names.index("DoS")])
            six, five = [], []
            for s in common:
                M = np.array(runs[m][s]["test"]["confusion_matrix"], float)
                six.append(_macro_f1_from_confusion(M))
                five.append(_macro_f1_from_confusion(np.array([[M[np.ix_(a, b)].sum() for b in groups] for a in groups])))
            rows.append({"Features": features, "Method": METHOD_LABELS[m], "n": len(common),
                         "Macro-F1, six classes": mean_sd(six), "Macro-F1, DDoS and DoS merged": mean_sd(five),
                         "Merged range": value_range(np.array(five))})
    return pd.DataFrame(rows)


def table_generalization_gap(cfg: dict, e1: dict) -> pd.DataFrame:
    """Validation versus test Macro-F1 of every E1 method on the same seeds.

    On CICIoMT2024 the validation split comes from the training capture files and the test split
    from separate capture files, so the gap measures how well a method transfers across sessions.
    """
    from ..experiments.detection import E1_METHODS

    seeds, rows = cfg["project"]["seeds"], []
    for dataset in e1:
        methods, common = _aligned(e1, dataset, E1_METHODS, seeds)
        for m in methods:
            val = np.array([e1[dataset][m][s]["val"]["macro_f1"] for s in common], float)
            test = _values(e1, dataset, m, common, "macro_f1")
            rows.append(
                {
                    "Dataset": DATASET_LABELS[dataset],
                    "Method": METHOD_LABELS[m],
                    "n": len(common),
                    "Validation Macro-F1": mean_sd(val),
                    "Test Macro-F1": mean_sd(test),
                    "Gap (validation - test)": mean_sd(val - test),
                    "Gap range": value_range(val - test),
                }
            )
    return pd.DataFrame(rows)


def tables_transmission(cfg: dict, e3: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    seeds = cfg["project"]["seeds"]
    if "wustl" not in e3:
        return pd.DataFrame(), pd.DataFrame()
    runs = e3["wustl"]
    methods = [m for m in ("proposed", "autoencoder") if m in runs]
    common = [s for s in seeds if all(s in runs[m] for m in methods)]
    v = lambda m, k: np.array([runs[m][s][k] for s in common], float)
    rows = []
    for m in methods:
        rows.append(
            {
                "Method": TX_LABELS[m],
                "Receiver RMSE": mean_sd(v(m, "bob_rmse_standardised")),
                "Eavesdropper RMSE": mean_sd(v(m, "eve_rmse_standardised")),
                "Mean-guess RMSE": mean_sd(v(m, "mean_guess_rmse_standardised")),
                "Eavesdropper / mean guess": mean_sd(v(m, "eve_to_mean_guess_ratio")),
                "Wrong-key RMSE": mean_sd(v(m, "wrong_key_rmse_standardised")) if m == "proposed" else "-",
                "Tamper rejection": mean_sd(v(m, "tamper_rejection_rate")),
                "Replay rejection": mean_sd(v(m, "replay_rejection_rate")),
                "Packet (bytes)": int(v(m, "packet_bytes")[0]),
            }
        )
    comparisons = []
    if len(methods) == 2:
        comparisons.append(("Keyed codec receiver RMSE vs unkeyed control receiver RMSE", v("proposed", "bob_rmse_standardised"), v("autoencoder", "bob_rmse_standardised")))
        comparisons.append(("Unkeyed control eavesdropper RMSE vs mean guess", v("autoencoder", "eve_rmse_standardised"), v("autoencoder", "mean_guess_rmse_standardised")))
    if "proposed" in methods:
        comparisons.append(("Keyed codec eavesdropper RMSE vs mean guess", v("proposed", "eve_rmse_standardised"), v("proposed", "mean_guess_rmse_standardised")))
    tests = [paired_tests(a, b) for _, a, b in comparisons]
    adjusted = holm([t["p"] for t in tests])
    adjusted_perm = holm([t["p_perm"] for t in tests])
    detail = pd.DataFrame(
        [
            {"Comparison": name, "n": len(common), "Mean difference": f"{t['mean_diff']:.4f}", "95% CI": f"[{t['ci95_low']:.4f}, {t['ci95_high']:.4f}]",
             "t (df)": f"{t['t']:.3f} ({t['df']})", "Raw p": format_p(t["p"]), "Holm p": format_p(p),
             "Permutation Holm p": format_p(pp), "Shapiro p": format_p(t["shapiro_p"])}
            for (name, _, _), t, p, pp in zip(comparisons, tests, adjusted, adjusted_perm)
        ]
    )
    return pd.DataFrame(rows), detail


def tables_overhead(e4: dict) -> pd.DataFrame:
    rows = []
    for dataset, by_method in e4.items():
        for _, seed_map in by_method.items():
            for result in seed_map.values():
                for row in result["rows"]:
                    rows.append(
                        {
                            "Dataset": DATASET_LABELS[dataset],
                            "Component": COMPONENT_LABELS.get(row["component"], row["component"]),
                            "Parameters (RF: tree nodes)": row["parameters"] if row["parameters"] is not None else "-",
                            "MACs": row["macs"] if row["macs"] is not None else "-",
                            "Median latency (us)": f"{row['median_us']:.1f}",
                            "95th percentile latency (us)": f"{row['p95_us']:.1f}",
                        }
                    )
    return pd.DataFrame(rows)


def _mean_sd(values: np.ndarray) -> tuple[float, float]:
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def figure_detection_panels(cfg: dict, e1: dict) -> list[dict]:
    """Mean and standard deviation of Macro-F1 and false alarm rate for Fig. S1."""
    from ..experiments.detection import E1_METHODS

    seeds, panels = cfg["project"]["seeds"], []
    for dataset in sorted(e1, reverse=True):
        methods, common = _aligned(e1, dataset, E1_METHODS, seeds)
        if not common:
            continue
        panels.append(
            {
                "dataset": DATASET_LABELS[dataset],
                "labels": [METHOD_LABELS[m] for m in methods],
                "macro_f1": tuple(zip(*[_mean_sd(_values(e1, dataset, m, common, "macro_f1")) for m in methods])),
                "far": tuple(zip(*[_mean_sd(_values(e1, dataset, m, common, "false_alarm_rate")) for m in methods])),
                "highlight": methods.index("proposed") if "proposed" in methods else None,
            }
        )
    return panels


def figure_ablation_data(cfg: dict, e1: dict, e2: dict, dataset: str = "ciciomt2024") -> tuple:
    """Labels, means, standard deviations and removal effects for Fig. S2."""
    from ..experiments.detection import E2_METHODS

    seeds = cfg["project"]["seeds"]
    if dataset not in e1 or dataset not in e2 or "proposed" not in e1[dataset]:
        return [], [], [], []
    merged = {dataset: {**e2[dataset], "proposed": e1[dataset]["proposed"]}}
    methods, common = _aligned(merged, dataset, ["proposed", *E2_METHODS], seeds)
    if not common:
        return [], [], [], []
    full = float(np.mean(_values(merged, dataset, "proposed", common, "macro_f1")))
    labels, mean, sd, deltas = [], [], [], []
    for m in methods:
        average, spread = _mean_sd(_values(merged, dataset, m, common, "macro_f1"))
        labels.append(METHOD_LABELS[m])
        mean.append(average)
        sd.append(spread)
        deltas.append(None if m == "proposed" else average - full)
    return labels, mean, sd, deltas


def figure_transmission_groups(cfg: dict, e3: dict) -> tuple[list[dict], float]:
    """Receiver, eavesdropper and wrong-key error of each method for Fig. S3."""
    seeds = cfg["project"]["seeds"]
    if "wustl" not in e3:
        return [], 0.0
    runs = e3["wustl"]
    methods = [m for m in ("proposed", "autoencoder") if m in runs]
    common = [s for s in seeds if all(s in runs[m] for m in methods)]
    if not common:
        return [], 0.0
    v = lambda m, k: np.array([runs[m][s][k] for s in common], float)
    groups = []
    for m in methods:
        values = {
            "Receiver": _mean_sd(v(m, "bob_rmse_standardised")),
            "Eavesdropper": _mean_sd(v(m, "eve_rmse_standardised")),
            "Wrong key": _mean_sd(v(m, "wrong_key_rmse_standardised")) if m == "proposed" else (None, None),
        }
        groups.append({"label": TX_LABELS[m], "values": values})
    return groups, float(np.mean(v(methods[0], "mean_guess_rmse_standardised")))


def figure_latency_paths(e4: dict, dataset: str = "wustl") -> list[dict]:
    """Gateway and server path components for Fig. S4, in processing order."""
    by_method = e4.get(dataset, {})
    rows = next((r["rows"] for seeds in by_method.values() for r in seeds.values()), None)
    if not rows:
        return []
    median = {row["component"]: row["median_us"] for row in rows}
    plans = [
        ("Gateway (detect, derive key, encode, seal)", [("Detector", "Proposed detector"), ("Key derivation", "Neural key derivation (HKDF)"), ("Payload encoder", "Payload encoder"), ("AES-256-GCM", "AES-256-GCM seal (raw payload)")]),
        ("Server (open, derive key, decode)", [("AES-256-GCM", "AES-256-GCM open (raw payload)"), ("Key derivation", "Neural key derivation (HKDF)"), ("Payload decoder", "Payload decoder")]),
    ]
    paths = []
    for label, parts in plans:
        chosen = [(name, median[key]) for name, key in parts if key in median]
        if len(chosen) == len(parts):
            paths.append({"label": label, "parts": chosen})
    return paths


def figure_encoding_data(cfg: dict, e1: dict, e2: dict, e5: dict) -> dict | None:
    """Per-seed values for the four panels of the encoding figure, on seeds common to all."""
    from ..experiments.encoding import BIN_SWEEP

    seeds, cic, wustl = cfg["project"]["seeds"], "ciciomt2024", "wustl"
    pool = {
        cic: {**e2.get(cic, {}), **e5.get(cic, {}), **{m: e1.get(cic, {}).get(m, {}) for m in ("mlp", "proposed")}},
        wustl: {"no_embedding_w": e5.get(wustl, {}).get("no_embedding", {}), "mlp_noenc_w": e5.get(wustl, {}).get("mlp_noenc", {}),
                **{m: e1.get(wustl, {}).get(m, {}) for m in ("mlp", "proposed")}},
    }
    needed = {cic: ["proposed", "no_module_a", "no_module_b", "no_embedding", *BIN_SWEEP, "mlp_iat_only", "mlp_no_iat"],
              wustl: ["proposed", "no_embedding_w", "mlp", "mlp_noenc_w"]}
    common = [s for s in seeds if all(s in pool[d].get(m, {}) for d in needed for m in needed[d])]
    if not common:
        return None
    f1 = lambda d, m: [pool[d][m][s]["test"]["macro_f1"] for s in common]
    recall = lambda m, c: [pool[cic][m][s]["test"]["per_class_recall"][c] for s in common]
    diff = lambda d, a, b: list(np.subtract(f1(d, a), f1(d, b)))
    classes = ["DDoS", "DoS", "Recon", "Spoofing"]
    return {
        "seeds": common,
        "ablation": {"Full model": f1(cic, "proposed"), "Without MAT": f1(cic, "no_module_a"),
                     "Without SAL": f1(cic, "no_module_b"), "Without encoding": f1(cic, "no_embedding")},
        "dose": {bins: f1(cic, method) for method, bins in BIN_SWEEP.items()},
        "recall": {name: {c: recall(m, c) for c in classes} for name, m in
                   (("All features encoded", "mlp"), ("Inter-arrival time only", "mlp_iat_only"),
                    ("All but inter-arrival time", "mlp_no_iat"), ("No encoding", "mlp_noenc"))},
        "effect": {"MLP, CICIoMT2024": diff(cic, "mlp", "mlp_noenc"), "GAN detector, CICIoMT2024": diff(cic, "proposed", "no_embedding"),
                   "MLP, WUSTL-EHMS-2020": diff(wustl, "mlp", "mlp_noenc_w"), "GAN detector, WUSTL-EHMS-2020": diff(wustl, "proposed", "no_embedding_w")},
    }


def figure_clock_data(cfg: dict, e1: dict, e2: dict, e5: dict, e6: dict) -> dict | None:
    """Per-seed values for the main result figure, on seeds common to every series it shows."""
    from ..experiments.detection import E1_METHODS

    seeds, cic, wustl = cfg["project"]["seeds"], "ciciomt2024", "wustl"
    with_clock = {**e1.get(cic, {}), **e5.get(cic, {}), "no_embedding": e2.get(cic, {}).get("no_embedding", {})}
    without = e6.get(cic, {})
    w = {**e1.get(wustl, {}), "no_embedding_w": e5.get(wustl, {}).get("no_embedding", {}),
         "mlp_noenc_w": e5.get(wustl, {}).get("mlp_noenc", {})}
    series = [(with_clock, m) for m in [*E1_METHODS, "no_embedding", "mlp_noenc", "mlp_iat_only", "mlp_no_iat"]]
    series += [(without, m) for m in [*E1_METHODS, "no_embedding", "mlp_noenc"]]
    series += [(w, m) for m in ("mlp", "proposed", "no_embedding_w", "mlp_noenc_w")]
    common = [s for s in seeds if all(s in pool.get(m, {}) for pool, m in series)]
    if not common:
        return None
    test = lambda pool, m, key="macro_f1": [pool[m][s]["test"][key] for s in common]
    recall = lambda pool, m, c: [pool[m][s]["test"]["per_class_recall"][c] for s in common]
    diff = lambda pool, a, b: list(np.subtract(test(pool, a), test(pool, b)))
    names = with_clock["proposed"][common[0]]["class_names"]
    return {
        "seeds": common,
        "methods": {METHOD_LABELS[m]: (test(with_clock, m), test(without, m)) for m in E1_METHODS},
        "classes": {c: (recall(with_clock, "proposed", c), recall(without, "proposed", c)) for c in names},
        "recall": {label: {c: recall(with_clock, m, c) for c in ("DDoS", "DoS", "Recon", "Spoofing")} for label, m in
                   (("All features encoded", "mlp"), ("iat encoded only", "mlp_iat_only"),
                    ("All but iat encoded", "mlp_no_iat"), ("No encoding", "mlp_noenc"))},
        "effect": {"MLP, CIC with iat": diff(with_clock, "mlp", "mlp_noenc"),
                   "GAN detector, CIC with iat": diff(with_clock, "proposed", "no_embedding"),
                   "MLP, CIC without iat": diff(without, "mlp", "mlp_noenc"),
                   "GAN detector, CIC without iat": diff(without, "proposed", "no_embedding"),
                   "MLP, WUSTL": diff(w, "mlp", "mlp_noenc_w"),
                   "GAN detector, WUSTL": diff(w, "proposed", "no_embedding_w")},
    }


def table_datasets(cfg: dict, datasets: list[str]) -> pd.DataFrame:
    seed = cfg["project"]["seeds"][0]
    rows = []
    for dataset in datasets:
        with open(get_path(cfg, "interim") / f"{dataset}.json", encoding="utf-8") as f:
            interim = json.load(f)
        with open(get_path(cfg, "processed") / dataset / f"seed_{seed}" / "meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        for i, name in enumerate(interim["class_names"]):
            rows.append({"Dataset": DATASET_LABELS[dataset], "Class": name, "Train": meta["train_counts"][i], "Validation": meta["val_counts"][i], "Test": meta["test_counts"][i]})
    return pd.DataFrame(rows)


def table_hyperparameters(cfg: dict) -> pd.DataFrame:
    rows = []
    for section in ("augment", "rf", "classifier", "gan", "transmission"):
        for name, value in cfg[section].items():
            rows.append({"Component": section, "Parameter": name, "Value": str(value)})
    return pd.DataFrame(rows)


def save_table(df: pd.DataFrame, folder: Path, stem: str) -> None:
    if df.empty:
        log.warning("Skipped empty table %s", stem)
        return
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / f"{stem}.csv", index=False, encoding="utf-8-sig")
    header = "| " + " | ".join(df.columns) + " |\n| " + " | ".join("---" for _ in df.columns) + " |\n"
    body = "".join("| " + " | ".join(str(v) for v in row) + " |\n" for row in df.itertuples(index=False))
    (folder / f"{stem}.md").write_text(header + body, encoding="utf-8")
